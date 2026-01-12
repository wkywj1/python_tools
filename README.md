# LLM Pressure Test

DeepSeek 大模型压测脚本，支持流式模式下的性能指标统计。

## 功能特性

- **TTFT (Time To First Token)**: 首字时间统计
- **TPS (Tokens Per Second)**: 每秒 token 生成数统计
- 支持并发压测
- 支持自定义提示词
- 生成详细的压测报告

## 安装依赖

```bash
pip install aiohttp
```

## 使用方法

### 基本用法

```bash
# 使用环境变量设置 API Key
export DEEPSEEK_API_KEY="your-api-key"
python llm_pressure_test.py

# 或直接通过参数传递
python llm_pressure_test.py --api-key your-api-key
```

### 参数说明

| 参数 | 缩写 | 默认值 | 说明 |
|------|------|--------|------|
| `--api-key` | | | API Key（也可通过 DEEPSEEK_API_KEY 环境变量设置）|
| `--base-url` | | `https://api.deepseek.com` | API 基础 URL |
| `--model` | | `deepseek-chat` | 模型名称 |
| `--concurrent` | `-c` | 10 | 并发请求数 |
| `--requests` | `-n` | 10 | 总请求数 |
| `--max-tokens` | | 512 | 最大生成 tokens 数 |
| `--prompt` | `-p` | | 单个提示词 |
| `--prompts-file` | `-f` | | 提示词文件（每行一个提示词）|
| `--output` | `-o` | | 结果输出文件名 |

### 示例

```bash
# 10 并发，执行 100 个请求
python llm_pressure_test.py -c 10 -n 100

# 使用自定义提示词
python llm_pressure_test.py -p "请解释什么是机器学习"

# 使用提示词文件
python llm_pressure_test.py -f prompts.txt -n 50
```

## 输出指标

- **TTFT**: 平均值、中位数、最小/最大值、P95、P99
- **TPS**: 单请求 TPS、整体 TPS
- **请求时长**: 平均值、中位数、最小/最大值
- **TPS 时间趋势**: 每秒 TPS 变化

## License

MIT
