# DNN 模型窃取攻击 — 复现步骤

本文档给出从零复现该攻击的完整步骤（环境、编译、依赖、运行）。

---

## 一、环境要求

- **操作系统**：Linux（已在 WSL2 / 常见发行版下验证）
- **构建工具**：`gcc`、`make`、`ar`
- **系统库**：GNU Scientific Library (GSL) 开发包
- **Python**：Python 3（建议 3.10+），`pip` 可用
- **可选**：`pyenv` 用于管理 Python 版本与虚拟环境

---

## 二、获取代码

从项目根目录开始（下文所有路径均相对于项目根目录 `mod_stealer26/`）：

```bash
cd /path/to/mod_stealer26
# 或：git clone <repo> mod_stealer26 && cd mod_stealer26
```

---

## 三、安装系统依赖

### 3.1 安装 GSL（后端编译必需）

- **Debian / Ubuntu：**
  ```bash
  sudo apt update && sudo apt install -y libgsl-dev
  ```
- **Fedora / RHEL：**
  ```bash
  sudo dnf install -y gsl-devel
  ```
- **Arch：**
  ```bash
  sudo pacman -S gsl
  ```

### 3.2（可选）使用 pyenv 管理 Python

```bash
# 安装 pyenv 后：
pyenv install 3.12.0
pyenv virtualenv 3.12.0 mstealer
cd /path/to/mod_stealer26 && pyenv local mstealer
```

---

## 四、编译后端

后端为 C 与 Cython，需按顺序在指定目录执行 `make`。

### 4.1 编译 libbooster（C 静态库 + 目标文件）

在项目根下执行：

```bash
cd mstealer/backend/booster/lib
make clean
make
```

- 若此前未安装 GSL，此处会报错 `gsl/gsl_spmatrix.h: No such file or directory`，请先完成 **第三节**。
- 成功后会生成 `libbooster.a` 及若干 `.o` 文件。

### 4.2 编译 booster 的 Cython 扩展

```bash
cd ..   # 进入 mstealer/backend/booster/
make
```

- 会调用 `python3 setup.py build_ext --inplace`，需要已安装 **Cython**（见下一节）。
- 成功后会生成 Cython 扩展（如 `booster*.so`），并清理 `build/` 与 `booster.c`。

### 4.3 一键执行（可选）

从项目根目录一次执行上述编译：

```bash
cd mstealer/backend/booster/lib && make clean && make && cd .. && make
```

---

## 五、安装 Python 依赖

所有 Python 依赖在项目根目录的 `requirements.txt` 中。

### 5.1 使用当前环境 + pip

```bash
cd /path/to/mod_stealer26
pip install -r requirements.txt
```

### 5.2 使用 pyenv 虚拟环境

若在第三节中已创建并激活 `mstealer` 等虚拟环境：

```bash
cd /path/to/mod_stealer26
pip install -r requirements.txt
```

依赖包括但不限于：Cython、TensorFlow、Keras、JAX、NumPy、SciPy、CVXPY、Gurobi、Frida、pytest 等。安装时间可能较长。

---

## 六、验证安装

### 6.1 检查后端与 DNN 行为（推荐先跑）

在项目根目录执行：

```bash
cd /path/to/mod_stealer26
./scripts/tests_dnn_accuracy.sh
```

- 会针对多种 instance 与激活函数运行 `model_stealer.py --tests`，用于验证 DNN 与后端是否正常。

### 6.2 单次攻击试跑（第一层 LP、instance 22）

```bash
cd /path/to/mod_stealer26
python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0
```

- 若输出无报错并完成攻击流程，说明环境与后端已就绪。

---

## 七、运行完整攻击演示

以下脚本均需在 **项目根目录** 下执行（脚本内会调用 `python model_stealer.py`）。

### 7.1 第一层攻击（LP，多 instance）

```bash
./scripts/tests_batch_attack_layer0_instances_22_23_24_31_lp.sh
```

- 可选参数（在脚本中或自行在命令行追加）：
  - `--turbo`：使用 C 后端加速
  - `--stats`：输出统计信息
  - `--cheat`：启用 cheat 模式（仅实验用）

### 7.2 第一层攻击（HP，SVD / 高精度）

```bash
./scripts/tests_batch_attack_layer0_instance_22_hp.sh
```

- 使用 `--hp` 多精度后端（mpmath）。

### 7.3 第一层攻击（instance 25、26）

```bash
./scripts/tests_batch_attack_layer0_instances_25_26_lp.sh
```

### 7.4 第一层攻击（近期测试，instance 60 等）

```bash
./scripts/tests_batch_attack_layer0_instance_recent_tests_lp.sh
```

### 7.5 第二层及以上攻击（layer ≥ 1，peel-off）

```bash
./scripts/tests_batch_attack_layerN_instance_24_lp.sh
```

- 部分命令使用 `unbuffer` 以保持输出不缓冲；若未安装，可去掉 `unbuffer` 或安装 `expect` 包。

---

## 八、项目结构速览（便于排查）

| 路径 | 说明 |
|------|------|
| `model_stealer.py` | 主入口：测试与攻击均由此脚本启动 |
| `mstealer/` | 攻击与 DNN 逻辑（libDNNLp、libDNNHp、display、linearzone、nlzone、config、attack_*、siever 等） |
| `mstealer/backend/booster/` | C + Cython 后端；`lib/` 生成 `libbooster.a`，`make` 生成 Cython 扩展 |
| `scripts/` | 批量测试与攻击脚本（`tests_*.sh`） |
| `models/` | 精简 DNN 模型及说明（见 `models/models.md`） |
| `requirements.txt` | Python 依赖列表 |

---

## 九、常见问题

1. **`gsl/gsl_spmatrix.h: No such file or directory`**  
   → 安装 GSL 开发包（见 3.1），然后重新执行第四节编译。

2. **`make clean` 报错 `rm: cannot remove '*.o': No such file or directory`**  
   → 已在本仓库的 Makefile 中改为 `rm -f *.o`（及 `*.a`），若仍报错请确认使用的是仓库内最新 Makefile。

3. **`ModuleNotFoundError: No module named 'Cython'`**  
   → 执行 `pip install -r requirements.txt` 或至少 `pip install Cython`，然后重新执行 4.2。

4. **脚本提示 `model_stealer.py` 找不到**  
   → 必须在项目根目录执行脚本，例如：`cd /path/to/mod_stealer26 && ./scripts/tests_xxx.sh`。

5. **Gurobi / 商业求解器**  
   → `requirements.txt` 中含 `gurobipy`；实际使用需安装 Gurobi 并配置许可证；若仅跑脚本中的默认用例，部分可能不强制需要。

---

## 十、复现步骤小结（清单）

- [ ] 1. 进入项目根目录  
- [ ] 2. 安装 GSL 开发包（见 三）  
- [ ] 3. （可选）配置 pyenv 虚拟环境  
- [ ] 4. 编译：`cd mstealer/backend/booster/lib && make clean && make && cd .. && make`  
- [ ] 5. 安装 Python 依赖：`pip install -r requirements.txt`  
- [ ] 6. 验证：`./scripts/tests_dnn_accuracy.sh` 或 6.2 单条攻击命令  
- [ ] 7. 按需运行 七 中对应攻击脚本  

完成以上步骤即可在本地复现 DNN 模型窃取攻击实验。

---

## 十一、对 CNN 模型的攻击（mod_stealer26_cnn）

> 本节说明如何在 `mod_stealer26_cnn` 中，使用原有 DNN 攻击算法迁移并攻击我们预先设计的 4 个无池化 CNN 模型：
> - `mnist_cnn_small`
> - `mnist_cnn_medium`
> - `cifar10_cnn_small`
> - `cifar10_cnn_medium`
>
> 这些模型均仅包含 Conv2D + ReLU + Flatten + Dense，便于在后端展开为等价的全连接 DNN，从而直接复用 DNN 攻击代码。

### 11.1 切换到 CNN 攻击项目副本

由于本项目是从原始 `mod_stealer26` 拷贝并修改而来，请确保在 CNN 版本的根目录下操作：

```bash
cd /home/cat/mod_stealer26_cnn
```

> 若你在其他路径，请替换为你本地的 `mod_stealer26_cnn` 真实路径。

**环境与后端编译**（GSL、`make`、`pip install -r requirements.txt` 等）与前文一至六节完全相同，不再重复。

### 11.2 训练可被攻击的 CNN 模型

本项目在 `models/cnn_models.py` 中定义了 4 个无池化 CNN 结构，并在 `scripts/` 中提供了对应的训练脚本。

在 `mod_stealer26_cnn` 根目录下执行以下命令训练并保存模型（可按需选择）：

#### 11.2.1 训练 MNIST - `mnist_cnn_small`

```bash
cd /home/cat/mod_stealer26_cnn
python scripts/train_mnist_cnn_small.py
```

运行完成后，模型会保存为：

```text
models/cnn/mnist_cnn_small.h5
```

#### 11.2.2 训练 MNIST - `mnist_cnn_medium`

```bash
cd /home/cat/mod_stealer26_cnn
python scripts/train_mnist_cnn_medium.py
```

生成的模型路径：

```text
models/cnn/mnist_cnn_medium.h5
```

#### 11.2.3 训练 CIFAR10 - `cifar10_cnn_small`

```bash
cd /home/cat/mod_stealer26_cnn
python scripts/train_cifar10_cnn_small.py
```

生成的模型路径：

```text
models/cnn/cifar10_cnn_small.h5
```

#### 11.2.4 训练 CIFAR10 - `cifar10_cnn_medium`

```bash
cd /home/cat/mod_stealer26_cnn
python scripts/train_cifar10_cnn_medium.py
```

生成的模型路径：

```text
models/cnn/cifar10_cnn_medium.h5
```

> 训练脚本全部使用 `float64` 精度（`tf.keras.backend.set_floatx("float64")`），以与 LP 后端（`libDNNLp`）和攻击算法的数值假设保持一致。

### 11.3 攻击方式一：仅攻击 CNN 的 Flatten+Dense 尾部

这一模式下，我们将 CNN 的卷积部分视作“特征提取器”，只对 Flatten 之后的全连接层进行攻击。  
这对迁移和调试攻击算法非常有用，且不需要对卷积层做显式矩阵展开。

#### 11.3.1 攻击 MNIST - `mnist_cnn_small` 的尾部 Dense

前提：已成功训练 `mnist_cnn_small`，存在文件 `models/cnn/mnist_cnn_small.h5`。

在项目根目录执行：

```bash
cd /home/cat/mod_stealer26_cnn
bash scripts/attack_mnist_cnn_small_tail_lp.sh
```

该脚本内部等价于：

```bash
python model_stealer.py \
  --attack layer0 \
  --layer 0 \
  --iterations 256 \
  --bound 128 \
  --cnn-model-dense-tail models/cnn/mnist_cnn_small.h5
```

含义说明：

- `--cnn-model-dense-tail`：从给定 CNN 模型中自动抽取 `Flatten` 之后的所有 Dense 层，视作一个独立的 DNN。  
- `--attack layer0 --layer 0`：将尾部 DNN 的第一层视为 `layer 0`，应用原有的第一层攻击算法。  
- `--iterations` / `--bound`：控制 siever 迭代次数与边界，可根据时间预算调整。

#### 11.3.2 对其他 CNN 尾部做类似攻击

你可以仿照上面的命令，直接在命令行中指定不同的 CNN 模型路径，例如：

```bash
# 攻击 mnist_cnn_medium 的 Flatten+Dense 尾部
cd /home/cat/mod_stealer26_cnn
python model_stealer.py \
  --attack layer0 \
  --layer 0 \
  --iterations 256 \
  --bound 128 \
  --cnn-model-dense-tail models/cnn/mnist_cnn_medium.h5

# 攻击 cifar10_cnn_small 的 Flatten+Dense 尾部
python model_stealer.py \
  --attack layer0 \
  --layer 0 \
  --iterations 256 \
  --bound 128 \
  --cnn-model-dense-tail models/cnn/cifar10_cnn_small.h5

# 攻击 cifar10_cnn_medium 的 Flatten+Dense 尾部
python model_stealer.py \
  --attack layer0 \
  --layer 0 \
  --iterations 256 \
  --bound 128 \
  --cnn-model-dense-tail models/cnn/cifar10_cnn_medium.h5
```

> 注意：`--cnn-model-dense-tail` 模式目前仅支持 LP 后端（不能同时加 `--hp`）。

### 11.4 攻击方式二：将完整 CNN 展开为等价全连接 DNN 后攻击（含卷积层）

在 `mod_stealer26_cnn` 中，我们扩展了 `libDNNLp`，可以把**不含池化的 CNN**（仅 Conv2D + ReLU + Flatten + Dense）显式展开为等价的全连接网络，然后用原来的 DNN 攻击算法逐层攻击。

#### 11.4.1 原理简述

- 对于每个 `Conv2D` 层，利用 `_conv2d_to_dense_matrix` 将其在给定输入形状 \((H, W, C)\) 下展开为一个巨大的稀疏矩阵 \(W\) 与偏置 \(b\)，使得：  
  \[
  \text{vec}(\text{Conv2D}(X)) = W \cdot \text{vec}(X) + b
  \]
- 将所有 Conv2D 顺序展开后，再接上原有的 Dense 层，得到一个等价的纯 Dense 网络（输入与输出与原 CNN 完全一致）。  
- 攻击算法（`attack_layer0` / `attack_layerN` 等）只看到一个标准 DNN，因此可以**无感知地**对“原本是卷积层”的部分进行签名/偏置恢复。

#### 11.4.2 对 `mnist_cnn_small` 做完整 CNN 攻击（含卷积层）

前提：

- 已训练好 `models/cnn/mnist_cnn_small.h5`。  
- 该模型结构为：`Conv2D(strides=2) + ReLU → Flatten → Dense → Dense`（无池化层）。

在项目根目录执行：

```bash
cd /home/cat/mod_stealer26_cnn
python model_stealer.py \
  --attack layer0 \
  --layer 0 \
  --iterations 256 \
  --bound 128 \
  --cnn-model-full models/cnn/mnist_cnn_small.h5
```

说明：

- `--cnn-model-full`：从给定 CNN 构建“完整等价 DNN”（包括卷积层）。  
- `--layer 0`：此时 `layer 0` 就是展开后的第一层（对应原 CNN 的 Conv2D）。  
- 你可以用 `--layer 1`、`--layer 2` 等来攻击后续等价层（如 Dense 部分）。

#### 11.4.3 对其他无池化 CNN 做完整攻击

对应命令如下（仍需位于项目根目录）：

```bash
# 完整攻击 mnist_cnn_medium
python model_stealer.py \
  --attack layer0 \
  --layer 0 \
  --iterations 256 \
  --bound 128 \
  --cnn-model-full models/cnn/mnist_cnn_medium.h5

# 完整攻击 cifar10_cnn_small
python model_stealer.py \
  --attack layer0 \
  --layer 0 \
  --iterations 128 \
  --bound 64 \
  --cnn-model-full models/cnn/cifar10_cnn_small.h5

# 完整攻击 cifar10_cnn_medium
python model_stealer.py \
  --attack layer0 \
  --layer 0 \
  --iterations 128 \
  --bound 64 \
  --cnn-model-full models/cnn/cifar10_cnn_medium.h5
```

> 对 CIFAR10 模型，卷积展开后的矩阵会比较大，建议从较小的 `iterations` / `bound` 开始实验，逐步调参以控制单次攻击时间在 1 小时以内。

### 11.5 CNN 攻击步骤清单

- [ ] 1. 确认已在 `mod_stealer26_cnn` 根目录，并完成 DNN 版的依赖安装与后端编译（同前文）。  
- [ ] 2. 使用 11.2 中的脚本训练一个或多个无池化 CNN 模型：  
      `train_mnist_cnn_small.py` / `train_mnist_cnn_medium.py` / `train_cifar10_cnn_small.py` / `train_cifar10_cnn_medium.py`。  
- [ ] 3. 若只想攻击 Dense 尾部，使用 11.3 中的 `--cnn-model-dense-tail` 命令。  
- [ ] 4. 若要对包含卷积层的完整 CNN 进行攻击，使用 11.4 中的 `--cnn-model-full` 命令。  
- [ ] 5. 根据时间与精度需求调节 `--iterations` 与 `--bound` 等参数，观察攻击成功率与运行时间。  

完成以上步骤，你即可在 `mod_stealer26_cnn` 中系统地复现“从 DNN 模型窃取攻击迁移到 CNN 模型”的全过程。 
