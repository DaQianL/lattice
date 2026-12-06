# -*- coding: utf-8 -*-
"""一键复现：按顺序跑 m01–m09，把指标写进 metrics/、图写进 figures/。

用法：
    python tools/run_all.py            # 全部
    python tools/run_all.py m01 m06    # 只跑指定几个

依赖见 requirements.txt。全程 CPU，约 6–10 分钟（m04 骨架评测最慢）。
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")

STEPS = [
    ("m01", "m01_relfn_eval.py", "关系函数 f_k：留出准确率、混淆矩阵、各变体对比"),
    ("m02", "m02_wordimp.py", "词重要性：留一段交叉验证、真人标注 ρ、残差图"),
    ("m03", "m03_role_position.py", "角色先验 vs 位置：五组设定 + 位置分箱曲线"),
    ("m04", "m04_skeleton_eval.py", "骨架提取：关系命中 / 分句 / 可用率 + 三组消融"),
    ("m05", "m05_skeleton_evo.py", "骨架演化（失败实验）：跨句骨架预测"),
    ("m06", "m06_compress_eval.py", "成品压缩机：多档压缩率下的召回/精确"),
    ("m06b", "m06b_seed_eval.py", "种子集口径复核：历史 77.9% 到底对应什么"),
    ("m06c", "m06c_rule_vs_ridge.py", "规则权重 vs 训练权重：成品打分是不是随机"),
    ("m07", "m07_weight_library.py", "词库级权重 v3/v4 诊断（失败实验）"),
    ("m08", "m08_attn_bias.py", "结构偏置注意力（失败实验）"),
    ("m09", "m09_train_curve.py", "关系函数训练曲线与早停收益"),
]


def main():
    want = [a.lower() for a in sys.argv[1:]]
    picked = [s for s in STEPS if not want or s[0] in want]
    if not picked:
        print("没有匹配的步骤。可选：" + ", ".join(s[0] for s in STEPS))
        return 1

    os.makedirs(os.path.join(ROOT, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)

    t_all = time.time()
    failed = []
    for key, fn, desc in picked:
        path = os.path.join(TOOLS, fn)
        if not os.path.exists(path):
            print("[跳过] %s 不存在" % fn)
            continue
        print("\n=== %s  %s ===" % (key, desc), flush=True)
        t0 = time.time()
        log = os.path.join(ROOT, "logs", key + ".log")
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            p = subprocess.run([sys.executable, path], cwd=TOOLS,
                               stdout=fh, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if p.returncode == 0:
            print("    完成 %.1fs，日志 logs/%s.log" % (dt, key), flush=True)
        else:
            print("    失败（退出码 %d），见 logs/%s.log" % (p.returncode, key), flush=True)
            failed.append(key)

    print("\n总耗时 %.1fs" % (time.time() - t_all))
    if failed:
        print("失败步骤：" + ", ".join(failed))
        return 1
    print("全部完成。指标在 metrics/，图在 figures/。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
