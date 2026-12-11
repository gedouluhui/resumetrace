# ResumeTrace

**checkpoint 能不能真正撑过一次进程退出？**

不是换一个 Python 对象，而是实际启动新解释器，比较连续训练与“保存 → 退出进程 → 重建 → 恢复”的差异。训练数据由你的训练代码重新读取，工具不会预先缓存一批数据喂给两边。

**0.2.3** 新增可编辑的离线冷恢复实验生成器、随包分发的报告 JSON Schema 与 CLI/API 校验，以及生成项目的端到端对照；此前可复现依赖矩阵、Windows Job Object 与 POSIX 进程组清理继续有效。**Unreleased** 新增可选 pytest fixture，可附带 JSON/HTML 证据，并用已安装 wheel 验证 PASS/DRIFT/INVALID。仍为预发行版，没有整仓独立终审。仅支持 CPU eager、小型确定性训练测试；不证明模型质量、收敛效果、未来步骤或未观测状态正确。无需 GPU、模型下载或 API key。

[免安装查看真实演示](https://gedouluhui.github.io/resumetrace/) · [验收与审查限制](docs/VALIDATION.md)

![终端实录](docs/assets/demo.svg)

*无故障的冷启动恢复通过；注入 `process-cache` 故障后，在第 4 步恢复时发生漂移，报告点名了具体不一致的状态路径。路径做了缩短，其余字符均为真实输出。原始转录：[docs/assets/demo.txt](docs/assets/demo.txt)。*

## 从源码运行

在仓库根目录、自己的 Python 3.10+ 虚拟环境中：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python -m resumetrace demo --fault none --json normal.json --html normal.html
python -m resumetrace demo --fault process-cache --json drift.json --html drift.html
```

第一条演示预期 `PASS`；第二条预期 `DRIFT`，退出码 1 表示发现差异，不是工具崩溃。直接用浏览器打开 HTML；不加载外部字体、脚本、CDN 或统计服务。不宣称已发布 PyPI，请从源码或实际发行 wheel 安装。

`process-cache` 使用真实小模型、Dropout、AdamW 和数据游标：故意把优化器状态放在模块全局字典，而不是 checkpoint。相同进程中重建对象可能成功，新进程则丢失这份状态。另有 `optimizer`、`rng`、`cursor`、`scheduler` 故障可选。

一个容易忽略的反例：scheduler 周期和断点对齐时，即使恢复错了，后面的 loss 仍可能一样。因此工具还要比较参数、优化器、随机数和显式声明的状态，不能只看 loss。

## 生成可编辑的冷恢复实验

在已安装 ResumeTrace 的环境中，把一个完整的小项目生成到空目录：

```bash
python -m resumetrace init --output my-resume-experiment
cd my-resume-experiment
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 预期 PASS，退出码 0
python -m resumetrace audit experiment:make_session --steps 4 --split 2 --json healthy.json --html healthy.html
python -m resumetrace validate-report healthy.json

# 预期 DRIFT，退出码 1：故意遗漏 scheduler 状态
python -m resumetrace audit experiment:make_session --config '{"break_resume":true}' --steps 4 --split 2 --json broken.json --html broken.html
python -m resumetrace validate-report broken.json
```

生成器只创建三个可编辑文件：`experiment.py`、`requirements.txt` 和 `.github/workflows/resume.yml`。实验在内存中合成小型数据，执行真实 CPU 训练，并保存模型、优化器、scheduler、数据游标和 Python/NumPy/Torch RNG 状态；不下载数据或模型，不使用 API key、遥测或隐藏运行依赖。生成工作流安装依赖、运行正常与故意损坏两组对照，要求损坏组退出 1，并上传两份报告；所有 Action 都固定到完整提交 SHA。`init` 不覆盖非空目录。依赖清单从固定的 `v0.2.3` GitHub Release tarball 安装 ResumeTrace，而不是从不存在的 PyPI 包安装；维护分叉时请改成自己的不可变发行地址。

## 接入你自己的训练

准备可导入的 `module:function` 工厂，接收一个 JSON 字典，返回具有以下四个方法的对象：

- `step()`：真正取下一批数据并完成一次优化器更新，返回非空的有限数值指标字典。
- `observe()`：返回相关 CPU 张量、普通字典/列表/元组与有限标量；必须只读，不消耗随机数。
- `save(directory)`：使用你原本的 checkpoint 逻辑写文件。
- `load(directory)`：恢复刚构建的新对象；工具不会替你补回遗漏状态。

完整可运行示例见 [custom_training.py](examples/custom_training.py)。从仓库根目录执行：

```bash
python -m resumetrace audit examples.custom_training:make_session --steps 6 --split 3 --json custom.json --html custom.html
```

也可以在 unittest/pytest 中调用：

```python
from resumetrace import audit_resume
result = audit_resume('your_project.training:make_session', steps=12, split=5)
assert result['status'] == 'PASS', result['first_divergence'] or result['error']
```

必须是新解释器能导入的模块工厂；不支持 notebook 内局部函数、闭包或直接传对象。回调是你明确提供的可信代码，不是沙箱。请使用隔离的小型实验，不要接有生产写入副作用的任务。

请暴露模型参数与 buffer、优化器状态与参数组顺序、scheduler、训练模式、私有 Generator、采样游标及其他相关 Python 状态。工具还会比较默认 CPU RNG，但无法推断应用隐藏状态或测试之外变化的数据。

### Pytest 集成（Unreleased）

安装可选依赖（包含 pytest 与 pytest-html）：

```bash
python -m pip install "resumetrace[pytest]"
```

`resumetrace` fixture 会自动加载，通过间接参数化接收 `audit_resume` 选项：

```python
import pytest

@pytest.mark.parametrize('resumetrace', [{
    'factory': 'your_project.training:make_session',
    'factory_config': {'experiment': 'tiny'},
    'steps': 12,
    'split': 5,
}], indirect=True)
def test_checkpoint_contract(resumetrace):
    report = resumetrace.assert_pass()
    assert report['control']['status'] == 'PASS'
```

`assert_pass()` 遇到 DRIFT 会附带 `first_divergence` 失败，遇到 INVALID 会附带结构化 `error` 失败；两种情况都不会跳过。故意制造的对照可使用 `assert_drift(phase='restore', step=5, paths=[...])` 或 `assert_invalid(reason='callback_error')`。所有断言 helper 都返回报告，重复访问只运行一次审计。

每次运行都会写入 `resumetrace-<node-id-hash>.json` 和 `.html`。默认放在 pytest 的 `tmp_path`；可用 `--resumetrace-report-dir DIR` 指定目录。使用 `--html=report.html` 时，pytest-html 会附带两个文件；其他报告器也会在 report section 中看到路径。

## 可选自动状态观察器

优化器 checkpoint 的整数 ID 和数值完全一致，也可能在恢复时绑定到了错误参数。新 `TorchSession` 直接读取真实参数对象与注册名称，不把序列化 ID 当作参数身份：

```python
from resumetrace import TorchSession

def make_session(config):
    return TorchSession(YourExistingSession(config), gradient_policy="ignore")
```

`YourExistingSession` 是你自己的训练类，需要普通实例属性 `model`、`optimizer`，以及原有 step/save/load；可选 observe 提供 scheduler、数据游标和私有生成器等状态。自动采集包含注册参数、全部注册 buffer、模块 train/eval、requires_grad、真实优化器归属与状态，不调用自定义 state_dict，不替你修复训练。

直接运行完整 SGD 示例：

```bash
python -m resumetrace audit examples.guarded_training:make_session --steps 3 --split 1 --json guarded.json --html guarded.html
python -m resumetrace audit examples.guarded_training:make_session --config '{"fault":"observer"}' --steps 3 --split 1 --json observer.json --html observer.html
python -m resumetrace audit examples.guarded_training:make_session --config '{"fault":"save"}' --steps 3 --split 1 --json save.json --html save.html
```

正常例预期 PASS；后两例分别在观察时清零权重、写完合法 checkpoint 后修改权重，预期 INVALID，报告具体检查、步数与差异路径。**save 副作用违反的是自选的纯度契约，不等于保存文件必然无法恢复。**未包裹的旧接口不会被强加这些新规则。

梯度策略为：`ignore` 默认不参与跨重启比较，允许下一步开头清梯度的合法训练循环；`capture` 精确比较梯度；`require_none` 要求观察时本来就已清空。三种策略的副作用检查都观察梯度，工具不会代清梯度。

自动适配器首批只支持原生 SGD/AdamW 和 CPU eager；参数／优化器状态／梯度之间共享存储、内部重叠或无法证明不重叠的布局、共享模型注册、自定义 Tensor／optimizer、超预算会返回 INVALID。未声明的 scheduler、数据、隐藏属性和文件／网络副作用依然不在保证内。新增报告明确展示覆盖范围与梯度策略；正常检查增加全状态指纹开销，不宣称免费或生产级全覆盖。

## 如何判读

JSON 报告使用 `schema_version: 1`。可用随安装包分发的 Draft 2020-12 schema 离线校验：

```bash
python -m resumetrace validate-report normal.json
# 成功输出 VALID，退出码 0；结构不符合 schema 时退出码 2
```

Python API 为 `resumetrace.validate_report(report)`：合法时原样返回报告，否则抛出带 JSON Pointer 路径的 `ReportValidationError`。校验不访问网络。每个输出文件单独原子发布，但 JSON 与 HTML 的跨文件发布不是事务。观察名称和用户提供的数值指标由你决定披露边界，不要在其中放秘密。

| 状态 | 含义 | CLI退出码 |
|---|---|---:|
| PASS | 确定性对照、保存前前缀、恢复边界和所测后续步骤都精确匹配 | 0 |
| DRIFT | 对照有效，但实际观测到差异；不能自动断言根因 | 1 |
| INVALID | 对照不稳定、缺文件、超时、不支持类型、超预算等，不能作出恢复结论 | 2 |

四个进程依次运行：连续基准、独立连续对照、运行前缀并保存退出、冷启动恢复。前一个保存进程成功退出后才启动恢复进程。每次观测必须覆盖你关注的参数、优化器、scheduler、训练模式、私有 Generator、采样游标及 Python 属性。

张量比较包含 shape、dtype 和逻辑值 SHA-256，不以范数相等冒充逐元素相等。报告不输出原始权重；明确返回的数值指标会展示。观察键名和指标仍需由使用者自行避免夹带秘密。默认不覆盖报告文件；需要替换时加 `--force`。

## 支持范围

只支持单进程 CPU eager、完整优化步边界；worker 内启用确定性算法并使用一个 intra-op 线程。不支持 CUDA、分布式、AMP、编译图、多进程 DataLoader 或用户后台线程，不保证跨机器/版本一致。父进程随机数与设置不改动。

短期观测一致不等于全部训练状态都正确；文件哈希也不是来源认证。默认每个 worker 超时为 120 秒。资源预算不足会明确返回 INVALID，而不是把局部比较包装成通过。

[pytest-torch](https://github.com/AKJ7/pytest-torch) 已提供恢复等价检查；本项目明确聚焦“真正的新进程、重新进入数据管线、独立连续对照和离线证据”，不宣称发明恢复测试。更完整的边界、使用方法与相关项目见 [英文 README](README.md)。

项目由 AI 辅助开发并通过实际执行与审查推进，不承诺 GitHub stars、外部用户采用或真实性能收益。MIT 许可。

## 快速开始与支持状态

### 问题
通过比较不间断执行与保存、退出、重建、冷恢复，测试训练能否在真实进程退出后正确续跑。

### 安装
```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu && python -m pip install .
```

### 成功命令
```sh
python -m resumetrace demo --fault none --json normal.json --html normal.html
```
预期：冷进程比较有效且匹配；退出码 0。

### 故意失败命令
```sh
python -m resumetrace demo --fault process-cache --json drift.json --html drift.html
```
预期：丢失的进程全局优化器状态被报告为 DRIFT；退出码 1。

### 证据与覆盖边界
证据包括四个真实 Python 进程、重复连续对照、数据管线重新进入、优化器/调度器/RNG/游标观察、严格 RNG 格式校验和 101 项本地测试。精确相等仅限于观察到的有限域和确定性 CPU eager 模式，不是通用可复现性保证。

### 支持状态
版本 0.2.3 支持 Python 3.10+ 和 CPU PyTorch。它仍是预发布版本，没有独立全项目批准。文档路径是源码或发布 wheel，不是猜测的 PyPI 包。维护为尽力而为，不提供 SLA。

### 限制
此版本不支持 GPU、分布式训练、AMP、编译图、后台线程、多进程数据加载器、自定义优化器和许多别名/布局情况。回调是受信任代码，可能产生任意副作用；预算不是进程 RSS 上限。
