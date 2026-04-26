"""
DeepSeek-V4 Demo Case 测试脚本
===============================
兼容两种后端：
  1. 本地 vLLM (启动后默认在 http://localhost:8000)
  2. DeepSeek 官方 API (https://api.deepseek.com)

用法：
  # 使用本地 vLLM
  python run_v4_demos.py --backend local

  # 使用 DeepSeek API（需要设置环境变量 DEEPSEEK_API_KEY）
  python run_v4_demos.py --backend api

  # 只跑某个 case
  python run_v4_demos.py --backend api --case 1

  # 跑所有 case
  python run_v4_demos.py --backend api --case all
"""

import argparse
import json
import os
import time
from openai import OpenAI


# ======================== 配置 ========================

BACKEND_CONFIG = {
    "local": {
        "base_url": "http://localhost:8000/v1",
        "api_key": "not-needed",
        "model": "DeepSeek-V4-Pro",  # vLLM 会用加载的模型名
    },
    "api": {
        "base_url": "https://api.deepseek.com",
        "api_key": os.getenv("DEEPSEEK_API_KEY", "sk-YOUR-KEY-HERE"),
        "model_pro": "deepseek-v4-pro",
        "model_flash": "deepseek-v4-flash",
    },
}

OUTPUT_DIR = "demo_results"


# ======================== 工具函数 ========================

def get_client(backend: str) -> OpenAI:
    cfg = BACKEND_CONFIG[backend]
    return OpenAI(
        base_url=cfg["base_url"],
        api_key=cfg.get("api_key", "not-needed"),
    )


def chat(client, model, messages, temperature=1.0, max_tokens=4096,
         enable_thinking=False, tools=None):
    """统一的聊天接口，支持 thinking 模式和工具调用"""
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if tools:
        kwargs["tools"] = tools
    if enable_thinking:
        kwargs["extra_body"] = {"enable_thinking": True}

    start = time.time()
    response = client.chat.completions.create(**kwargs)
    elapsed = time.time() - start

    choice = response.choices[0]
    result = {
        "content": choice.message.content,
        "role": choice.message.role,
        "finish_reason": choice.finish_reason,
        "elapsed_sec": round(elapsed, 2),
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        } if response.usage else None,
    }

    if hasattr(choice.message, "reasoning_content") and choice.message.reasoning_content:
        result["reasoning_content"] = choice.message.reasoning_content
    if hasattr(choice.message, "tool_calls") and choice.message.tool_calls:
        result["tool_calls"] = [
            {"function": tc.function.name, "arguments": tc.function.arguments}
            for tc in choice.message.tool_calls
        ]

    return result


def save_result(case_name, result):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{case_name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  -> 结果已保存到 {path}")


def print_result(result):
    print(f"  耗时: {result['elapsed_sec']}s")
    if result.get("usage"):
        u = result["usage"]
        print(f"  Token 用量: prompt={u['prompt_tokens']}, "
              f"completion={u['completion_tokens']}, total={u['total_tokens']}")
    if result.get("reasoning_content"):
        thinking = result["reasoning_content"]
        preview = thinking[:500] + "..." if len(thinking) > 500 else thinking
        print(f"  [思考过程] {preview}")
    if result.get("tool_calls"):
        for tc in result["tool_calls"]:
            print(f"  [工具调用] {tc['function']}({tc['arguments']})")
    content = result.get("content", "")
    if content:
        preview = content[:800] + "..." if len(content) > 800 else content
        print(f"  [回答] {preview}")


# ======================== Case 1: 三种推理模式对比 ========================

MATH_PROBLEM = """
求所有满足以下条件的正整数 n：n 能被 n 的各位数字之和整除，
且 n + 1 也能被 n + 1 的各位数字之和整除，
且 100 ≤ n ≤ 200。
列出所有满足条件的 n，并给出证明过程。
"""

def case1_reasoning_modes(client, backend):
    """Case 1: 三种推理模式对比（对应论文 5.2 节）"""
    print("\n" + "=" * 60)
    print("Case 1: 三种推理模式对比")
    print("对应论文：5.2 三种推理模式 (Non-think / Think High / Think Max)")
    print("=" * 60)

    cfg = BACKEND_CONFIG[backend]
    model = cfg.get("model_pro") or cfg.get("model")
    messages = [{"role": "user", "content": MATH_PROBLEM.strip()}]

    modes = [
        ("non_think", False, 4096, "Non-think: 快速直觉回答"),
        ("think_high", True, 16384, "Think High: 有意识逻辑分析"),
        ("think_max", True, 65536, "Think Max: 极限推理"),
    ]

    all_results = {}
    for mode_name, thinking, max_tokens, desc in modes:
        print(f"\n--- {desc} ---")
        result = chat(client, model, messages,
                      max_tokens=max_tokens, enable_thinking=thinking)
        all_results[mode_name] = result
        print_result(result)

    save_result("case1_reasoning_modes", {
        "problem": MATH_PROBLEM.strip(),
        "results": all_results,
    })


# ======================== Case 2: 长上下文 ========================

def case2_long_context(client, backend):
    """Case 2: 长上下文 Needle-in-a-Haystack（对应论文 CSA+HCA）"""
    print("\n" + "=" * 60)
    print("Case 2: 长上下文能力测试")
    print("对应论文：2.3 CSA + HCA 混合注意力（百万 token 高效支持）")
    print("=" * 60)

    cfg = BACKEND_CONFIG[backend]
    model = cfg.get("model_pro") or cfg.get("model")

    # 方案 A：把 V4 论文喂进去问技术细节
    pdf_path = os.path.join(os.path.dirname(__file__), "DeepSeek_V4.pdf")
    if os.path.exists(pdf_path):
        print("  发现 DeepSeek_V4.pdf，读取论文内容...")
        try:
            with open(pdf_path, "r", encoding="utf-8", errors="ignore") as f:
                paper_text = f.read()[:200000]  # 取前 200K 字符
        except Exception:
            paper_text = None
    else:
        paper_text = None

    if paper_text and len(paper_text) > 10000:
        prompt = (
            "以下是 DeepSeek-V4 的技术报告全文：\n\n"
            + paper_text
            + "\n\n请回答以下问题：\n"
            "1. DeepSeek-V4-Pro 的 CSA 压缩率 m 是多少？HCA 的压缩率 m' 是多少？\n"
            "2. V4-Pro 有多少个路由专家？每个 token 激活几个？\n"
            "3. Muon 优化器的 Newton-Schulz 迭代共做几次？分几个阶段？\n"
            "4. V4-Flash 前两层用什么注意力机制？V4-Pro 呢？"
        )
    else:
        # 方案 B：用重复文本 + 隐藏信息
        print("  未找到论文 PDF，使用合成长文本测试...")
        filler = "这是一段关于人工智能发展历史的背景材料。" * 2000
        needle = "\n\n【重要信息】本次实验的验证密钥是：星辰-7492-DELTA。\n\n"
        insert_pos = len(filler) // 2
        long_text = filler[:insert_pos] + needle + filler[insert_pos:]
        prompt = (
            long_text
            + "\n\n请回答：文中提到的验证密钥是什么？请精确引用原文。"
        )

    messages = [{"role": "user", "content": prompt}]
    print(f"  输入长度: ~{len(prompt)} 字符")

    result = chat(client, model, messages, max_tokens=2048)
    print_result(result)
    save_result("case2_long_context", {
        "input_char_count": len(prompt),
        "result": result,
    })


# ======================== Case 3: Flash vs Pro 知识对比 ========================

KNOWLEDGE_QUESTIONS = [
    "2024 年诺贝尔物理学奖授予了哪些人？他们的具体贡献是什么？请给出详细信息。",
    "SpaceX Starship 第四次试飞 (IFT-4) 的具体日期是什么？取得了哪些关键成果？",
    "请问 Transformer 论文 'Attention is All You Need' 一共有几位作者？请列出所有作者的名字。",
]

REASONING_QUESTION = """
写一个 Python 函数，输入一个整数列表，返回其中所有连续子数组的最大乘积。
要求：时间复杂度 O(n)，处理负数和零的情况。给出完整代码和测试用例。
"""

def case3_flash_vs_pro(client, backend):
    """Case 3: Flash vs Pro 知识对比（对应论文 6.3 节）"""
    print("\n" + "=" * 60)
    print("Case 3: Flash vs Pro 知识对比")
    print("对应论文：6.3 Flash vs Pro（知识差距巨大，推理差距不大）")
    print("=" * 60)

    cfg = BACKEND_CONFIG[backend]

    if backend == "api":
        models = [cfg["model_flash"], cfg["model_pro"]]
    else:
        models = [cfg.get("model")]
        print("  [注意] 本地只有一个模型，仅测试当前加载的模型")

    all_results = {}
    for model in models:
        print(f"\n--- 模型: {model} ---")
        model_results = {}

        print("  [知识类问题]")
        for i, q in enumerate(KNOWLEDGE_QUESTIONS):
            print(f"    Q{i+1}: {q[:50]}...")
            messages = [{"role": "user", "content": q}]
            result = chat(client, model, messages, max_tokens=2048)
            model_results[f"knowledge_q{i+1}"] = result
            print(f"      -> {result['elapsed_sec']}s, "
                  f"{result.get('usage', {}).get('completion_tokens', '?')} tokens")

        print("  [推理类问题]")
        messages = [{"role": "user", "content": REASONING_QUESTION.strip()}]
        result = chat(client, model, messages, max_tokens=4096)
        model_results["reasoning"] = result
        print(f"      -> {result['elapsed_sec']}s, "
              f"{result.get('usage', {}).get('completion_tokens', '?')} tokens")

        all_results[model] = model_results

    save_result("case3_flash_vs_pro", all_results)


# ======================== Case 4: 代码能力 ========================

CODE_SELFUNDERSTAND = """
请用 Python 实现 DeepSeek-V4 的 CSA（Compressed Sparse Attention）中的 KV 压缩流程。

要求：
1. 实现 4:1 压缩比（每 4 个 token 压缩为 1 条 KV）
2. 实现重叠设计（两组 C_a / C_b，相邻 block 有信息交叠）
3. 包含 Softmax 加权求和步骤
4. 处理第一个 block 的边界情况（前面没有 C_b 可用）
5. 代码需要有清晰的注释

请同时解释：为什么需要两组 C_a/C_b 的重叠设计？如果只用一组会有什么问题？
"""

CODE_LEETCODE = """
实现一个 LRU Cache，要求：
1. get(key) 和 put(key, value) 都是 O(1) 时间复杂度
2. 当容量满时，淘汰最久未使用的 key
3. 用 Python 实现，不要用 collections.OrderedDict
4. 给出完整的测试用例，覆盖边界情况

请在 <think> 中先分析数据结构选择和设计思路，再给出实现。
"""

def case4_coding(client, backend):
    """Case 4: 代码能力（对应论文 6.1 节 LiveCodeBench）"""
    print("\n" + "=" * 60)
    print("Case 4: 代码能力 + 自我理解")
    print("对应论文：6.1 LiveCodeBench 93.5，首次开源匹配闭源")
    print("=" * 60)

    cfg = BACKEND_CONFIG[backend]
    model = cfg.get("model_pro") or cfg.get("model")

    print("\n--- 4A: 让 V4 实现自己的 CSA 架构 ---")
    messages = [{"role": "user", "content": CODE_SELFUNDERSTAND.strip()}]
    result_a = chat(client, model, messages, max_tokens=8192, enable_thinking=True)
    print_result(result_a)

    print("\n--- 4B: LRU Cache 实现 (Think 模式) ---")
    messages = [{"role": "user", "content": CODE_LEETCODE.strip()}]
    result_b = chat(client, model, messages, max_tokens=8192, enable_thinking=True)
    print_result(result_b)

    save_result("case4_coding", {
        "csa_implementation": result_a,
        "lru_cache": result_b,
    })


# ======================== Case 5: 工具调用 ========================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"},
                    "date": {"type": "string", "description": "日期，格式 YYYY-MM-DD"},
                },
                "required": ["city", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_product",
            "description": "在电商平台搜索商品",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                    "sort_by": {
                        "type": "string",
                        "enum": ["price_asc", "price_desc", "rating", "sales"],
                        "description": "排序方式",
                    },
                },
                "required": ["query"],
            },
        },
    },
]

MOCK_TOOL_RESPONSES = {
    "get_weather": json.dumps({
        "city": "北京", "date": "2026-04-27",
        "weather": "多云转小雨", "temp_high": 22, "temp_low": 13,
        "humidity": 65, "wind": "北风3级",
    }, ensure_ascii=False),
}

def case5_tool_calling(client, backend):
    """Case 5: 工具调用 / Agent（对应论文 5.3 节 Interleaved Thinking）"""
    print("\n" + "=" * 60)
    print("Case 5: 工具调用 / Agent 能力")
    print("对应论文：5.3 Interleaved Thinking + Tool Call")
    print("=" * 60)

    cfg = BACKEND_CONFIG[backend]
    model = cfg.get("model_pro") or cfg.get("model")

    messages = [
        {"role": "user", "content": (
            "帮我完成以下任务：\n"
            "1. 查询北京明天（2026-04-27）的天气\n"
            "2. 如果会下雨，帮我搜索一把评价最好的折叠伞\n"
            "3. 根据天气给出穿搭建议"
        )}
    ]

    print("\n--- 第一轮：模型规划 + 发起工具调用 ---")
    result1 = chat(client, model, messages, max_tokens=4096,
                   enable_thinking=True, tools=TOOLS)
    print_result(result1)

    conversation = [{"round": 1, "result": result1}]

    if result1.get("tool_calls"):
        tc = result1["tool_calls"][0]
        print(f"\n--- 模拟工具返回: {tc['function']} ---")
        mock_response = MOCK_TOOL_RESPONSES.get(
            tc["function"], '{"result": "模拟数据"}')
        print(f"  返回: {mock_response}")

        messages.append({"role": "assistant", "content": result1["content"],
                         "tool_calls": [{"id": "call_001", "type": "function",
                                         "function": {"name": tc["function"],
                                                      "arguments": tc["arguments"]}}]})
        messages.append({"role": "tool", "tool_call_id": "call_001",
                         "content": mock_response})

        print("\n--- 第二轮：模型处理工具结果 ---")
        result2 = chat(client, model, messages, max_tokens=4096,
                       enable_thinking=True, tools=TOOLS)
        print_result(result2)
        conversation.append({"round": 2, "result": result2})

    save_result("case5_tool_calling", {"conversation": conversation})


# ======================== 主入口 ========================

CASES = {
    "1": ("三种推理模式对比", case1_reasoning_modes),
    "2": ("长上下文能力", case2_long_context),
    "3": ("Flash vs Pro 知识对比", case3_flash_vs_pro),
    "4": ("代码能力", case4_coding),
    "5": ("工具调用 / Agent", case5_tool_calling),
}

def main():
    parser = argparse.ArgumentParser(description="DeepSeek-V4 Demo Case 测试")
    parser.add_argument("--backend", choices=["local", "api"], default="api",
                        help="local=本地vLLM, api=DeepSeek官方API")
    parser.add_argument("--case", default="all",
                        help="要跑的 case 编号 (1-5) 或 all")
    args = parser.parse_args()

    client = get_client(args.backend)
    print(f"后端: {args.backend}")
    print(f"API 地址: {BACKEND_CONFIG[args.backend]['base_url']}")

    if args.case == "all":
        cases_to_run = list(CASES.keys())
    else:
        cases_to_run = [args.case]

    for case_id in cases_to_run:
        if case_id not in CASES:
            print(f"未知 case: {case_id}，可选: {list(CASES.keys())}")
            continue
        name, func = CASES[case_id]
        print(f"\n{'#' * 60}")
        print(f"# 开始 Case {case_id}: {name}")
        print(f"{'#' * 60}")
        try:
            func(client, args.backend)
        except Exception as e:
            print(f"  [错误] Case {case_id} 失败: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n所有结果保存在 ./{OUTPUT_DIR}/ 目录下")


if __name__ == "__main__":
    main()
