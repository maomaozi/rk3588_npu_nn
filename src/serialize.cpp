/**
 * 权重序列化实现
 *
 * 文件格式 (小端):
 *   magic    : "NNW2"  (4 字节)
 *   num_ops  : u32     (Graph 中 op 总数)
 *   每个 op:
 *     n_params  : u32
 *     n_persist : u32
 *     每个张量(先 params 后 persistent):
 *       dtype : u8        (DType)
 *       ndim  : u8
 *       dims  : i32 × ndim
 *       nbytes: u64
 *       data  : nbytes 字节
 */
#include "nn/serialize.hpp"
#include "nn/device.hpp"

#include <fstream>
#include <stdexcept>
#include <cstring>
#include <vector>

namespace nn {

namespace {

void write_header(std::ofstream& f, DType dt, const Tensor::Ptr& t, uint64_t nbytes) {
    uint8_t d = (uint8_t)dt, nd = (uint8_t)t->ndim();
    f.write((char*)&d, 1);
    f.write((char*)&nd, 1);
    for (int i = 0; i < nd; i++) { int32_t dim = t->dim(i); f.write((char*)&dim, 4); }
    f.write((char*)&nbytes, 8);
}

// 写一个可训练参数：fp32 用 master(无则由 fp16 cast)，fp16 用计算权重
void write_param(std::ofstream& f, const Tensor::Ptr& p, const Tensor::Ptr& master, DType sd) {
    int n = p->numel();
    if (sd == DType::Float32) {
        write_header(f, DType::Float32, p, (uint64_t)n * 4);
        std::vector<float> buf(n);
        if (master) { auto* m = master->f32(); for (int k = 0; k < n; k++) buf[k] = m[k]; }
        else        { auto* w = p->f16();     for (int k = 0; k < n; k++) buf[k] = (float)w[k]; }
        f.write((char*)buf.data(), (uint64_t)n * 4);
    } else {
        write_header(f, DType::Float16, p, (uint64_t)n * 2);
        f.write((char*)p->f16(), (uint64_t)n * 2);
    }
}

// 写持久缓冲：按原生 dtype 原样
void write_plain(std::ofstream& f, const Tensor::Ptr& t) {
    int n = t->numel();
    uint64_t nb = (uint64_t)n * dtype_size(t->dtype());
    write_header(f, t->dtype(), t, nb);
    f.write((char*)t->f16(), nb);   // f16()=基址，按字节写
}

struct TensorHdr { DType dt; std::vector<int> dims; uint64_t nbytes; };
TensorHdr read_header(std::ifstream& f) {
    uint8_t d, nd;
    f.read((char*)&d, 1);
    f.read((char*)&nd, 1);
    TensorHdr h; h.dt = (DType)d; h.dims.resize(nd);
    for (int i = 0; i < nd; i++) { int32_t dim; f.read((char*)&dim, 4); h.dims[i] = dim; }
    f.read((char*)&h.nbytes, 8);
    return h;
}

void check_shape(const TensorHdr& h, const Tensor::Ptr& t, const char* what) {
    if ((int)h.dims.size() != t->ndim() || h.dims != t->shape())
        throw std::runtime_error(std::string("load_weights: ") + what + " 形状不匹配 ("
            + t->shape_str() + ")");
}

} // namespace

void save_weights(const Graph& g, const std::string& path, DType save_dtype) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("save_weights: 无法打开 " + path);
    f.write("NNW2", 4);
    uint32_t num_ops = (uint32_t)g.ops().size();
    f.write((char*)&num_ops, 4);

    for (auto& op : g.ops()) {
        auto persist = op->persistent_buffers();
        uint32_t np = (uint32_t)op->params_.size();
        uint32_t ns = (uint32_t)persist.size();
        f.write((char*)&np, 4);
        f.write((char*)&ns, 4);
        for (size_t i = 0; i < op->params_.size(); i++) {
            Tensor::Ptr master = (op->master_.size() == op->params_.size()) ? op->master_[i] : nullptr;
            write_param(f, op->params_[i], master, save_dtype);
        }
        for (auto& b : persist) write_plain(f, b);
    }
}

void load_weights(Graph& g, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("load_weights: 无法打开 " + path);
    char magic[4]; f.read(magic, 4);
    if (std::memcmp(magic, "NNW2", 4) != 0)
        throw std::runtime_error("load_weights: 非法文件(magic 不符)");
    uint32_t num_ops; f.read((char*)&num_ops, 4);
    if (num_ops != g.ops().size())
        throw std::runtime_error("load_weights: op 数不匹配，模型结构不同");

    for (auto& op : g.ops()) {
        uint32_t np, ns; f.read((char*)&np, 4); f.read((char*)&ns, 4);
        auto persist = op->persistent_buffers();
        if (np != op->params_.size() || ns != persist.size())
            throw std::runtime_error("load_weights: 某层的张量数不匹配");

        if (op->master_.size() != op->params_.size())
            op->master_.assign(op->params_.size(), nullptr);

        // 可训练参数：写回 fp16 计算权重 + fp32 主权重
        for (size_t i = 0; i < op->params_.size(); i++) {
            auto h = read_header(f);
            auto& p = op->params_[i];
            check_shape(h, p, "param");
            int n = p->numel();
            std::vector<char> raw(h.nbytes);
            f.read(raw.data(), h.nbytes);
            if (!op->master_[i]) op->master_[i] = Tensor::create(p->shape(), DType::Float32);
            auto* w = p->f16();
            auto* m = op->master_[i]->f32();
            if (h.dt == DType::Float32) {
                auto* src = (float*)raw.data();
                for (int k = 0; k < n; k++) { m[k] = src[k]; w[k] = (float16)src[k]; }
            } else {
                auto* src = (float16*)raw.data();
                for (int k = 0; k < n; k++) { float v = (float)src[k]; m[k] = v; w[k] = (float16)v; }
            }
        }
        // 持久缓冲：原样写回
        for (auto& b : persist) {
            auto h = read_header(f);
            check_shape(h, b, "persistent");
            f.read((char*)b->f16(), h.nbytes);
        }

        op->sync_derived_weights();   // 重建 WT 等派生量
    }
    Device::instance().finish();
}

} // namespace nn
