# 硬件数据与校准状态

本表是 `src/catalog/devices.ts` 的可读快照。单位：显存用 GB（10^9 B），HBM 带宽为单向 GB/s，算力为 dense（非稀疏）值；若官方页只给稀疏值，表中标注“稀疏/2”。

## 1. 设备表

| 设备 | 显存 / 带宽 | BF16/FP16 | FP8 | FP4 | INT8 | L2 | SM/AI Core | 启动 | 校准状态 |
|---|---|---|---|---|---|---|---|---|---|
| NVIDIA H100 SXM | 80 GB / 3.35 TB/s | 989.5 TF | 1.98 PF | — | 1.98 POPS | 50 MB | 132 | 1.5 µs* | datasheet |
| NVIDIA H200 SXM | 141 GB / 4.8 TB/s | 989.5 TF | 1.98 PF | — | 1.98 POPS | 50 MB | 132 | 1.5 µs* | datasheet |
| NVIDIA B200 SXM | 192 GB / 8.0 TB/s | 2.25 PF | 4.5 PF | 9.0 PF | 4.5 POPS | 126 MB* | 148* | 1.5 µs* | datasheet |
| NVIDIA A100 SXM | 80 GB / 2.039 TB/s | 312 TF | — | — | 624 TOPS | 40 MB | 108 | 1.5 µs* | datasheet |
| NVIDIA L40S | 48 GB / 864 GB/s | 362.05 TF | 733 TF | — | 733 TOPS | 96 MB | 142 | 1.5 µs* | datasheet |
| NVIDIA RTX 4090 | 24 GB / 1.008 TB/s | 165.2 TF | 330.4 TF | — | 330.4 TOPS | 72 MB | 128 | 1.5 µs* | datasheet |
| NVIDIA H20 | 96 GB / 4.0 TB/s | 148 TF | 296 TF | — | 296 TOPS | 50 MB* | 78 | 1.5 µs* | datasheet |
| 昇腾 910B | 64 GB / 800 GB/s | 280 TF | — | — | 560 TOPS | 128 MB* | 32* | 3.5 µs* | estimated |
| 昇腾 910C | 128 GB / 3.2 TB/s | 780 TF | — | — | 1.56 POPS | 256 MB* | 64* | 3.5 µs* | estimated |
| 昇腾 910C（单 die） | 64 GB / 1.6 TB/s | 390 TF | — | — | 780 TOPS | 128 MB* | 32* | 3.5 µs* | estimated |
| 昇腾 950DT | 96 GB / 4.0 TB/s | 425 TF | 804 TF | 1.561 PF | 804 TOPS | 128 MB* | 64* | 2.1 µs* | datasheet |

`*` = 估算/推导字段，不是厂商公布的完整 SKU 参数。`—` = 该设备未声明该精度路径。

## 2. 字段来源与算法

| 设备 | 官方依据 | 折算方式 |
|---|---|---|
| H100 | NVIDIA H100 产品页 | BF16/FP8 官方给稀疏值，dense = 稀疏/2；INT8 dense 同 FP8 |
| H200 | NVIDIA H200 产品页 | 计算与 H100 SXM 相同；HBM 4.8 TB/s、141 GB |
| B200 | NVIDIA B200/HGX 页 | 8-GPU HGX 稀疏总量 / 8 / 2 得 dense；每 GPU 192 GB、8 TB/s |
| A100 | NVIDIA A100 产品页 | 官方 dense BF16/FP16 312 TF、INT8 624 TOPS；无 FP8 |
| L40S | NVIDIA L40S 产品页 | 官方 dense Tensor Core 值 |
| RTX 4090 | NVIDIA RTX 4090 页 | 稀疏值 / 2；FP8/INT8 按 Ada 规格 |
| H20 | NVIDIA H20 公开规格 | 96 GB、4 TB/s、148 TF BF16、296 TF FP8 |
| 910B | Atlas 800T A2 公开口径 | 8 NPU 2.24 PF FP16 => 280 TF/NPU；64 GB、800 GB/s 为公开口径 |
| 910C | Atlas 900 A3 公开口径 | 当前取保守 780 TF BF16；128 GB、3.2 TB/s；FP8 未声明 |
| 910C 单 die | 910C 双 die 封装 / 2 | 64 GB、1.6 TB/s、390 TF BF16、780 TOPS INT8；die 级资源拆分是推导值，不是厂商 SKU |
| 950DT | Atlas 650E 产品页 | 整机 768 GB、3.40 PF FP16、6.43 PF FP8、12.48 PF FP4、4.0 TB/s，均 /8 |

## 3. 校准状态

- `datasheet`：显存、HBM、主要 dense 精度峰值来自厂商公开页或有明确折算规则。
- `estimated`：910B/910C 的 SKU 差异大，公开数字不足以锁定具体型号；算力、L2、AI Core 数、tile、launch 中有估算。
- `measured`：**目前没有**。本机只有 RTX 2060 Max-Q，无法对 H100/H200/B200/910B/910C/950DT 做 kernel 采样。
- 效率档：全部设备仍使用 `assumed-v1`（compute 0.7 / HBM 0.7 / L2 0.8 / network 0.85），`efficiencyStatus = assumed`。这不是校准值。

## 4. 真正的 per-op 校准需要什么

每台设备至少采集以下样本：

```json
{
  "deviceId": "nvidia-h100-sxm-80gb",
  "samples": [
    {
      "id": "gemm-4096x4096x4096",
      "shape": "M=4096 N=4096 K=4096",
      "deviceUs": 123.4,
      "computeUs": 100.0,
      "hbmUs": 80.0,
      "l2Us": 40.0,
      "fixedUs": 1.5,
      "split": "train"
    }
  ]
}
```

然后运行：

```bash
node tools/calibrate.mjs --input samples.json --output efficiency.json --version calibrated-h100-v1
```

工具会网格搜索 compute/HBM/L2 效率，输出 train/holdout 中位 APE、P90、偏差方向；在“资产管理 → 导入离线校准效率档”显式导入后，场景配置里选择该效率档才会生效。只有拿到真实 `deviceUs` 与引擎中间量（`computeUs/hbmUs/l2Us/fixedUs`）时，才应把设备状态从 `assumed` 改为 `measured`。

## 5. 接口与拓扑口径

- 节点内带宽统一存**单向**值：NVIDIA NVLink 4 900 GB/s 双向 → 450 GB/s；NVLink 5 1.8 TB/s 双向 → 900 GB/s；昇腾 650E 784 GB/s 双向 → 392 GB/s。
- 跨域 400Gb/s IB/RoCE ≈ 50 GB/s 单向；200GE ≈ 25 GB/s 单向。
- 910B/910C 拓扑的 HCCS/UB 具体路径没有完整公开规格，当前按 392 GB/s 域内推导，状态 `partial`。Atlas 900 A3 按 **8×910C 双 die 封装 = 16 个逻辑 die、单节点 16 die 域**建模；跨节点 fabric 未建模，PD 预算超过 16 die 时按多节点枚举。910C 单 die 是封装规格的一半，属于推导资源，不是独立 SKU。

## 6. 已知缺口

1. 910B/910C 具体 SKU（910B3/B4、910C 型号、910C 单 die 资源拆分）未锁定；需要厂商白皮书或实测。
2. B200 的 L2 容量、SM 数、launch 开销为估算；NVIDIA 产品页未给出单 GPU 这些字段。
3. 所有设备的 L2 带宽、tile、vector 峰值、launch 开销均为工程假设，缺 per-op 采样。
4. 效率档没有任何真实测量样本；当前只完成规格级校准，不能宣称性能已校准。
