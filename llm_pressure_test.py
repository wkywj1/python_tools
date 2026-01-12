"""
DeepSeek 大模型压测脚本
支持流式模式下的性能指标统计：
1. TTFT (Time To First Token): 首字时间
2. TPS (Tokens Per Second): 每秒 token 生成数
"""

import asyncio
import aiohttp
import time
import json
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from collections import defaultdict
import statistics
import argparse
from datetime import datetime
import os


@dataclass
class RequestMetrics:
    """单次请求的指标"""
    prompt: str
    ttft_ms: float = 0.0  # 首字时间（毫秒）
    total_tokens: int = 0
    total_duration_ms: float = 0.0
    tokens: List[Dict[str, Any]] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None
    start_time: float = 0.0
    end_time: float = 0.0

    @property
    def tps(self) -> float:
        """计算每秒 token 生成数"""
        if self.ttft_ms == 0 or self.total_duration_ms <= self.ttft_ms:
            return 0.0
        generation_time_s = (self.total_duration_ms - self.ttft_ms) / 1000
        if generation_time_s <= 0:
            return 0.0
        return self.total_tokens / generation_time_s


class DeepSeekPressureTest:
    """DeepSeek 压测类"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        max_concurrent: int = 10,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_concurrent = max_concurrent
        self.session: Optional[aiohttp.ClientSession] = None
        self.results: List[RequestMetrics] = []

    async def __aenter__(self):
        """异步上下文管理器入口"""
        timeout = aiohttp.ClientTimeout(total=300, connect=30)
        self.session = aiohttp.ClientSession(timeout=timeout)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器退出"""
        if self.session:
            await self.session.close()

    async def single_request(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 1.0,
    ) -> RequestMetrics:
        """
        发起单次流式请求

        Args:
            prompt: 提示词
            max_tokens: 最大生成 token 数
            temperature: 温度参数

        Returns:
            RequestMetrics: 请求指标
        """
        metrics = RequestMetrics(prompt=prompt)
        metrics.start_time = time.time()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }

        first_token_time = None
        tokens_received = []

        try:
            async with self.session.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=payload,
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    metrics.success = False
                    metrics.error = f"HTTP {response.status}: {error_text}"
                    metrics.end_time = time.time()
                    metrics.total_duration_ms = (metrics.end_time - metrics.start_time) * 1000
                    return metrics

                async for line in response.content:
                    line = line.decode('utf-8').strip()

                    if not line or line == "data: [DONE]":
                        continue

                    if line.startswith("data: "):
                        data_str = line[6:]  # Remove "data: " prefix

                        try:
                            data = json.loads(data_str)
                            delta = data["choices"][0]["delta"]

                            # 记录首字时间
                            if first_token_time is None and (
                                "content" in delta or delta.get("content")
                            ):
                                first_token_time = time.time()
                                metrics.ttft_ms = (first_token_time - metrics.start_time) * 1000

                            # 记录 token
                            if "content" in delta and delta["content"]:
                                token_time = time.time()
                                tokens_received.append({
                                    "content": delta["content"],
                                    "timestamp": token_time,
                                })

                                # 提取 reasoning_content (DeepSeek R1)
                                if "reasoning_content" in delta and delta["reasoning_content"]:
                                    tokens_received[-1]["reasoning_content"] = delta["reasoning_content"]

                        except json.JSONDecodeError:
                            continue

        except asyncio.TimeoutError:
            metrics.success = False
            metrics.error = "Request timeout"
        except Exception as e:
            metrics.success = False
            metrics.error = str(e)

        metrics.end_time = time.time()
        metrics.total_duration_ms = (metrics.end_time - metrics.start_time) * 1000
        metrics.tokens = tokens_received

        # 计算 token 数量（简单按字符估算，实际应使用 tokenizer）
        if tokens_received:
            full_content = "".join(t["content"] for t in tokens_received)
            # 中文约 2 字符/token，英文约 4 字符/token 的粗略估算
            # 更精确的方式需要使用 tiktoken
            metrics.total_tokens = len(full_content)

        return metrics

    async def run_concurrent_test(
        self,
        prompts: List[str],
        max_tokens: int = 512,
        temperature: float = 1.0,
    ) -> List[RequestMetrics]:
        """
        并发压测

        Args:
            prompts: 提示词列表
            max_tokens: 最大生成 token 数
            temperature: 温度参数

        Returns:
            List[RequestMetrics]: 所有请求的指标
        """
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def bounded_request(prompt: str) -> RequestMetrics:
            async with semaphore:
                return await self.single_request(prompt, max_tokens, temperature)

        tasks = [bounded_request(prompt) for prompt in prompts]
        self.results = await asyncio.gather(*tasks)
        return self.results

    def calculate_statistics(self) -> Dict[str, Any]:
        """计算统计数据"""
        successful = [r for r in self.results if r.success]
        failed = [r for r in self.results if not r.success]

        if not successful:
            return {
                "total_requests": len(self.results),
                "successful": 0,
                "failed": len(failed),
                "success_rate": 0.0,
            }

        ttfts = [r.ttft_ms for r in successful]
        tps_list = [r.tps for r in successful if r.tps > 0]
        durations = [r.total_duration_ms for r in successful]
        total_tokens = sum(r.total_tokens for r in successful)

        # 实时 TPS：每个请求的 token 数除以总时间，再除以并发数
        total_time_s = max(r.end_time for r in successful) - min(r.start_time for r in successful)
        overall_tps = total_tokens / total_time_s if total_time_s > 0 else 0

        # 每秒 TPS 变化趋势
        tps_over_time = self._calculate_tps_over_time(successful)

        return {
            "total_requests": len(self.results),
            "successful": len(successful),
            "failed": len(failed),
            "success_rate": len(successful) / len(self.results) * 100,
            "ttft": {
                "avg_ms": statistics.mean(ttfts),
                "median_ms": statistics.median(ttfts),
                "min_ms": min(ttfts),
                "max_ms": max(ttfts),
                "p95_ms": self._percentile(ttfts, 95),
                "p99_ms": self._percentile(ttfts, 99),
            },
            "tps": {
                "avg_per_request": statistics.mean(tps_list) if tps_list else 0,
                "median_per_request": statistics.median(tps_list) if tps_list else 0,
                "min_per_request": min(tps_list) if tps_list else 0,
                "max_per_request": max(tps_list) if tps_list else 0,
                "overall_tokens_per_sec": overall_tps,
            },
            "duration": {
                "avg_ms": statistics.mean(durations),
                "median_ms": statistics.median(durations),
                "min_ms": min(durations),
                "max_ms": max(durations),
            },
            "total_tokens": total_tokens,
            "total_time_s": total_time_s,
            "tps_over_time": tps_over_time,
        }

    def _calculate_tps_over_time(
        self, results: List[RequestMetrics], interval_seconds: float = 1.0
    ) -> List[Dict[str, Any]]:
        """计算每秒 TPS 变化趋势"""
        if not results:
            return []

        start_time = min(r.start_time for r in results)
        end_time = max(r.end_time for r in results)
        total_intervals = int((end_time - start_time) / interval_seconds) + 1

        tps_by_interval = defaultdict(int)

        for result in results:
            if result.ttft_ms == 0:
                continue

            token_start_time = result.start_time + result.ttft_ms / 1000
            duration = (result.end_time - token_start_time)

            if duration > 0:
                # 将 tokens 分配到各个时间间隔
                tokens_per_interval = result.total_tokens / (duration / interval_seconds)

                for i in range(total_intervals):
                    interval_start = start_time + i * interval_seconds
                    interval_end = interval_start + interval_seconds

                    # 检查这个时间间隔是否在生成期间
                    if token_start_time < interval_end and result.end_time > interval_start:
                        overlap_start = max(token_start_time, interval_start)
                        overlap_end = min(result.end_time, interval_end)
                        overlap_ratio = (overlap_end - overlap_start) / interval_seconds
                        tps_by_interval[i] += result.total_tokens * overlap_ratio / interval_seconds

        tps_over_time = []
        for i in sorted(tps_by_interval.keys()):
            tps_over_time.append({
                "second": i,
                "timestamp": start_time + i * interval_seconds,
                "tps": tps_by_interval[i],
            })

        return tps_over_time

    @staticmethod
    def _percentile(data: List[float], p: float) -> float:
        """计算百分位数"""
        if not data:
            return 0.0
        sorted_data = sorted(data)
        k = (len(sorted_data) - 1) * p / 100
        f = int(k)
        c = k - f
        if f + 1 < len(sorted_data):
            return sorted_data[f] + c * (sorted_data[f + 1] - sorted_data[f])
        return sorted_data[f]

    def print_report(self):
        """打印压测报告"""
        stats = self.calculate_statistics()

        print("\n" + "=" * 60)
        print("DeepSeek 压测报告")
        print("=" * 60)
        print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"模型: {self.model}")
        print(f"并发数: {self.max_concurrent}")
        print("-" * 60)

        print(f"总请求数: {stats['total_requests']}")
        print(f"成功: {stats['successful']} | 失败: {stats['failed']}")
        print(f"成功率: {stats['success_rate']:.2f}%")

        if stats['successful'] == 0:
            print("\n没有成功的请求！")
            return

        print("\n" + "-" * 60)
        print("TTFT (首字时间 - Time to First Token)")
        print("-" * 60)
        ttft = stats['ttft']
        print(f"平均:     {ttft['avg_ms']:.2f} ms")
        print(f"中位数:   {ttft['median_ms']:.2f} ms")
        print(f"最小:     {ttft['min_ms']:.2f} ms")
        print(f"最大:     {ttft['max_ms']:.2f} ms")
        print(f"P95:      {ttft['p95_ms']:.2f} ms")
        print(f"P99:      {ttft['p99_ms']:.2f} ms")

        print("\n" + "-" * 60)
        print("TPS (Tokens Per Second - 每秒生成数)")
        print("-" * 60)
        tps = stats['tps']
        print(f"单请求平均:   {tps['avg_per_request']:.2f} tokens/s")
        print(f"单请求中位数: {tps['median_per_request']:.2f} tokens/s")
        print(f"单请求最小:   {tps['min_per_request']:.2f} tokens/s")
        print(f"单请求最大:   {tps['max_per_request']:.2f} tokens/s")
        print(f"整体TPS:      {tps['overall_tokens_per_sec']:.2f} tokens/s")

        print("\n" + "-" * 60)
        print("请求时长")
        print("-" * 60)
        duration = stats['duration']
        print(f"平均:     {duration['avg_ms']:.2f} ms")
        print(f"中位数:   {duration['median_ms']:.2f} ms")
        print(f"最小:     {duration['min_ms']:.2f} ms")
        print(f"最大:     {duration['max_ms']:.2f} ms")

        print("\n" + "-" * 60)
        print(f"总生成 tokens: {stats['total_tokens']}")
        print(f"总耗时: {stats['total_time_s']:.2f} 秒")
        print("=" * 60)

        # 打印 TPS 随时间变化趋势（前10秒和后10秒）
        if stats['tps_over_time']:
            print("\nTPS 时间趋势（部分）:")
            print("-" * 40)
            for entry in stats['tps_over_time'][:10]:
                print(f"第 {entry['second']:3d} 秒: {entry['tps']:8.2f} tokens/s")
            if len(stats['tps_over_time']) > 20:
                print("...")
                for entry in stats['tps_over_time'][-10:]:
                    print(f"第 {entry['second']:3d} 秒: {entry['tps']:8.2f} tokens/s")

    def save_results(self, filename: str = None):
        """保存结果到 JSON 文件"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"pressure_test_results_{timestamp}.json"

        stats = self.calculate_statistics()
        results_data = {
            "metadata": {
                "model": self.model,
                "max_concurrent": self.max_concurrent,
                "timestamp": datetime.now().isoformat(),
            },
            "statistics": stats,
            "raw_results": [
                {
                    "prompt": r.prompt[:100],  # 只保留前100字符
                    "ttft_ms": r.ttft_ms,
                    "total_tokens": r.total_tokens,
                    "total_duration_ms": r.total_duration_ms,
                    "tps": r.tps,
                    "success": r.success,
                    "error": r.error,
                }
                for r in self.results
            ],
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)

        print(f"\n结果已保存到: {filename}")


async def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="DeepSeek 大模型压测工具")
    parser.add_argument("--api-key", type=str, help="API Key (也可通过 DEEPSEEK_API_KEY 环境变量设置)")
    parser.add_argument("--base-url", type=str, default="https://api.deepseek.com", help="API 基础 URL")
    parser.add_argument("--model", type=str, default="deepseek-chat", help="模型名称")
    parser.add_argument("--concurrent", "-c", type=int, default=10, help="并发请求数")
    parser.add_argument("--requests", "-n", type=int, default=10, help="总请求数")
    parser.add_argument("--max-tokens", type=int, default=512, help="最大生成 tokens 数")
    parser.add_argument("--prompt", "-p", type=str, help="单个提示词（与 --prompts-file 互斥）")
    parser.add_argument("--prompts-file", "-f", type=str, help="提示词文件（每行一个提示词）")
    parser.add_argument("--output", "-o", type=str, help="结果输出文件名")

    args = parser.parse_args()

    # 获取 API Key
    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("错误: 请通过 --api-key 参数或 DEEPSEEK_API_KEY 环境变量提供 API Key")
        return

    # 准备提示词
    prompts = []
    if args.prompt:
        prompts = [args.prompt] * args.requests
    elif args.prompts_file:
        with open(args.prompts_file, 'r', encoding='utf-8') as f:
            prompts = [line.strip() for line in f if line.strip()]
        # 扩展或截断到请求数
        if len(prompts) < args.requests:
            prompts = prompts * (args.requests // len(prompts) + 1)
        prompts = prompts[:args.requests]
    else:
        # 默认提示词
        default_prompts = [
            "请介绍一下Python的异步编程模型",
            "解释什么是深度学习",
            "如何优化数据库查询性能",
            "请解释HTTP和HTTPS的区别",
            "什么是微服务架构",
            "请解释RESTful API的设计原则",
            "什么是Docker容器技术",
            "解释什么是Redis缓存",
            "请介绍Git版本控制系统",
            "什么是设计模式，请举例说明",
        ]
        prompts = default_prompts[:args.requests]

    print(f"开始压测: {args.requests} 个请求, 并发数 {args.concurrent}")

    async with DeepSeekPressureTest(
        api_key=api_key,
        base_url=args.base_url,
        model=args.model,
        max_concurrent=args.concurrent,
    ) as tester:
        await tester.run_concurrent_test(
            prompts=prompts,
            max_tokens=args.max_tokens,
        )
        tester.print_report()

        if args.output or "--output" in str(args):
            tester.save_results(args.output)
        else:
            # 默认保存结果
            tester.save_results()


if __name__ == "__main__":
    asyncio.run(main())
