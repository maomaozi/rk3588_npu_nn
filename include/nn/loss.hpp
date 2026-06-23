#pragma once
/**
 * Loss —— 损失算子契约（混入接口）
 *
 * 损失类算子（SoftmaxCrossEntropy / MSELoss / CrossEntropy ...）在继承 Op 之外
 * 再继承本接口，向上层驱动器（如 Trainer）暴露统一的标量读取方式：
 *   - loss()    本次前向算出的标量损失
 *   - metrics() 前向中顺带算出的附带指标（如 accuracy），按 name/value 返回
 *
 * 这样 Trainer 只需在**构造期**做一次 dynamic_cast<Loss*> 即可识别损失节点，
 * 之后每步通过裸接口指针读取，不再需要知道具体算子类型，也无运行时 downcast。
 *
 * 扩展新损失：让其同时继承 Op 与 Loss，实现 loss()（及可选 metrics()）即可，
 * Trainer 无需任何改动。
 */
#include <vector>

namespace nn {

/// 一个具名标量指标（前向中已算好，零额外计算）。
/// name 指向静态字符串字面量，生命周期与程序一致，故用裸 const char*。
struct MetricVal {
    const char* name;
    float       value;
};

class Loss {
public:
    virtual ~Loss() = default;

    /// 本次前向算出的标量损失。
    virtual float loss() const = 0;

    /// 前向顺带算出的附带指标（默认无）。
    virtual std::vector<MetricVal> metrics() const { return {}; }
};

} // namespace nn
