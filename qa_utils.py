"""
问答工具模块：实现基于PageIndex的问答功能
包含树搜索、内容提取和答案生成功能
"""

import json
import logging
from typing import Dict, List, Optional, Tuple
from openai import OpenAI, AsyncOpenAI
from pageindex.utils import remove_fields

logger = logging.getLogger(__name__)


def compress_tree_structure(tree: List[Dict], max_nodes: int = 500, keep_fields: List[str] = None) -> List[Dict]:
    """
    压缩树结构以减少token消耗

    Args:
        tree: 原始树结构
        max_nodes: 保留的最大节点数
        keep_fields: 保留的字段列表

    Returns:
        压缩后的树结构
    """
    if keep_fields is None:
        keep_fields = ['node_id', 'title', 'structure']  # 只保留最核心的字段

    compressed = []
    node_count = 0

    def compress_node(node):
        nonlocal node_count
        if node_count >= max_nodes:
            return None

        # 创建压缩节点
        compressed_node = {}
        for field in keep_fields:
            if field in node:
                compressed_node[field] = node[field]

        node_count += 1

        # 递归处理子节点
        if 'nodes' in node and node['nodes']:
            compressed_children = []
            for child in node['nodes']:
                child_compressed = compress_node(child)
                if child_compressed:
                    compressed_children.append(child_compressed)
            if compressed_children:
                compressed_node['nodes'] = compressed_children

        return compressed_node if compressed_node else None

    for node in tree:
        compressed_node = compress_node(node)
        if compressed_node:
            compressed.append(compressed_node)

    return compressed


def estimate_tokens(text: str) -> int:
    """
    估算文本的token数量（粗略估计：1 token ≈ 4 字符）

    Args:
        text: 输入文本

    Returns:
        估算的token数量
    """
    return len(text) // 4


def build_search_prompt(tree_without_text: List[Dict], question: str, history_text: str = "",
                       max_tree_tokens: int = 30000) -> str:
    """
    构建树搜索提示词

    Args:
        tree_without_text: 不包含text字段的文档树结构
        question: 用户问题
        history_text: 对话历史文本
        max_tree_tokens: 树结构的最大token数（用于截断）

    Returns:
        搜索提示词
    """
    history_block = ""
    if history_text:
        history_block = f"\n\n对话上下文:\n{history_text}"

    # 先压缩树结构
    compressed_tree = compress_tree_structure(tree_without_text, max_nodes=500)

    # 转换为JSON并估算token数
    tree_json = json.dumps(compressed_tree, indent=2, ensure_ascii=False)
    tree_tokens = estimate_tokens(tree_json)

    # 如果还是太大，进一步压缩
    if tree_tokens > max_tree_tokens:
        logger.warning(f"树结构token数({tree_tokens})超过限制({max_tree_tokens})，进一步压缩")
        # 减少节点数量
        max_nodes = 500 * max_tree_tokens // tree_tokens
        compressed_tree = compress_tree_structure(tree_without_text, max_nodes=max_nodes)
        tree_json = json.dumps(compressed_tree, indent=2, ensure_ascii=False)
        tree_tokens = estimate_tokens(tree_json)
        logger.info(f"压缩后树结构token数: {tree_tokens}")

    prompt = f"""你是一个专业的文档检索助手。我有一个文档的层次结构，你需要找出哪些节点包含回答问题所需的信息。

文档结构:
{tree_json}{history_block}

用户问题: {question}

请分析这个问题，并返回包含相关信息的节点ID列表。返回JSON格式:
{{
    "reasoning": "你的分析过程",
    "node_list": ["node_id_1", "node_id_2", ...]
}}

只返回JSON，不要其他内容。"""

    # 最终检查
    total_tokens = estimate_tokens(prompt)
    if total_tokens > 40000:  # 留一些安全边距
        logger.warning(f"搜索提示词token数({total_tokens})仍然过大，可能导致API调用失败")

    return prompt


def build_answer_prompt(context: str, question: str, system_prompt: str = "") -> str:
    """
    构建答案生成提示词

    Args:
        context: 提取的文档上下文
        question: 用户问题
        system_prompt: 系统提示词（可选）

    Returns:
        答案生成提示词
    """
    base_prompt = f"""基于以下文档内容回答问题:

{context}

问题: {question}

请给出详细的答案，如果文档中没有相关信息，请明确说明。"""

    if system_prompt:
        base_prompt = f"{system_prompt}\n\n{base_prompt}"

    return base_prompt


def build_history_text(history: List[Tuple[str, str]], max_turns: int = 0) -> str:
    """
    构建对话历史文本

    Args:
        history: 对话历史列表 [(user_msg, assistant_msg), ...]
        max_turns: 最大历史轮数（0表示不使用历史）

    Returns:
        格式化的历史文本
    """
    if not history or max_turns <= 0:
        return ""

    history_for_prompt = history[-max_turns:] if max_turns > 0 else []
    lines = []
    for user_msg, assistant_msg in history_for_prompt:
        if user_msg:
            lines.append(f"用户: {user_msg}")
        if assistant_msg:
            lines.append(f"助手: {assistant_msg}")
    return "\n".join(lines)


def build_history_messages(history: List[Tuple[str, str]], max_turns: int = 0) -> List[Dict]:
    """
    构建用于API的消息历史

    Args:
        history: 对话历史列表
        max_turns: 最大历史轮数

    Returns:
        消息列表
    """
    if not history or max_turns <= 0:
        return []

    messages = []
    history_for_prompt = history[-max_turns:] if max_turns > 0 else history
    for user_msg, assistant_msg in history_for_prompt:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            messages.append({"role": "assistant", "content": assistant_msg})
    return messages


async def tree_search(
    tree: List[Dict],
    question: str,
    tree_search_model: str,
    api_key: str,
    api_base: str = "",
    history_text: str = "",
    node_map: Optional[Dict] = None
) -> Tuple[List[str], str]:
    """
    基于树结构搜索相关节点

    Args:
        tree: 文档树结构
        question: 用户问题
        tree_search_model: 树搜索模型
        api_key: API密钥
        api_base: API基础URL
        history_text: 对话历史文本
        node_map: 节点ID到节点内容的映射（用于验证）

    Returns:
        (节点列表, 推理过程)
    """
    # 移除text字段以减小token消耗
    tree_without_text = remove_fields([node.copy() for node in tree], fields=['text', 'summary', 'description'])

    # 构建搜索提示（自动压缩）
    search_prompt = build_search_prompt(tree_without_text, question, history_text, max_tree_tokens=30000)

    # 调用API进行树搜索
    client = OpenAI(api_key=api_key, base_url=api_base if api_base else None)

    logger.info(f"调用树搜索API: {tree_search_model}")
    logger.info(f"搜索提示词长度: {len(search_prompt)} 字符, 约 {estimate_tokens(search_prompt)} tokens")

    try:
        search_response = client.chat.completions.create(
            model=tree_search_model,
            messages=[{"role": "user", "content": search_prompt}],
            temperature=0
        )
    except Exception as e:
        error_msg = str(e)
        if "maximum context length" in error_msg or "tokens" in error_msg:
            # 如果仍然超长，尝试更激进的压缩
            logger.warning(f"树搜索失败，尝试更激进的压缩: {e}")
            compressed_tree = compress_tree_structure(tree_without_text, max_nodes=100)
            tree_json = json.dumps(compressed_tree, indent=2, ensure_ascii=False)

            search_prompt = f"""你是一个专业的文档检索助手。我有一个文档的层次结构，你需要找出哪些节点包含回答问题所需的信息。

文档结构:
{tree_json}{history_text if history_text else ""}

用户问题: {question}

请分析这个问题，并返回包含相关信息的节点ID列表。返回JSON格式:
{{
    "reasoning": "你的分析过程",
    "node_list": ["node_id_1", "node_id_2", ...]
}}

只返回JSON，不要其他内容。"""

            logger.info(f"压缩后提示词长度: {len(search_prompt)} 字符, 约 {estimate_tokens(search_prompt)} tokens")
            search_response = client.chat.completions.create(
                model=tree_search_model,
                messages=[{"role": "user", "content": search_prompt}],
                temperature=0
            )
        else:
            raise

    # 提取响应
    search_content = search_response.choices[0].message.content.strip()

    # 移除可能的markdown标记
    if search_content.startswith("```json"):
        search_content = search_content[7:]
    if search_content.startswith("```"):
        search_content = search_content[3:]
    if search_content.endswith("```"):
        search_content = search_content[:-3]
    search_content = search_content.strip()

    # 解析JSON
    try:
        tree_search_result = json.loads(search_content)
    except json.JSONDecodeError as e:
        logger.error(f"树搜索结果解析失败: {e}\n原始内容: {search_content}")
        raise ValueError(f"无法解析树搜索结果: {e}")

    node_list = tree_search_result.get("node_list", [])
    reasoning = tree_search_result.get("reasoning", "")

    # 去重
    seen = set()
    deduped = []
    for node_id in node_list:
        if node_id not in seen:
            seen.add(node_id)
            deduped.append(node_id)
    node_list = deduped

    # 验证节点是否存在（如果提供了node_map）
    if node_map:
        valid_nodes = []
        for node_id in node_list:
            if node_id in node_map:
                valid_nodes.append(node_id)
            else:
                logger.warning(f"节点 {node_id} 不在节点映射中，已忽略")
        node_list = valid_nodes

    logger.info(f"树搜索完成，找到 {len(node_list)} 个相关节点: {node_list}")
    return node_list, reasoning


def extract_context_from_nodes(
    node_list: List[str],
    node_map: Dict,
    include_title: bool = True
) -> str:
    """
    从节点列表中提取文档上下文
    优先使用text字段，如果不存在则使用summary字段

    Args:
        node_list: 节点ID列表
        node_map: 节点ID到节点内容的映射
        include_title: 是否包含节点标题

    Returns:
        提取的文档上下文
    """
    context_parts = []

    for nid in node_list:
        if nid not in node_map:
            logger.warning(f"节点 {nid} 不在节点映射中")
            continue

        node = node_map[nid]

        # 优先使用text字段，如果不存在则使用summary字段
        node_content = None
        content_type = None

        if 'text' in node and node['text'] and node['text'].strip():
            node_content = node['text']
            content_type = 'text'
        elif 'summary' in node and node['summary'] and node['summary'].strip():
            node_content = node['summary']
            content_type = 'summary'
        else:
            logger.warning(f"节点 {nid} 既没有text也没有summary内容")
            continue

        if include_title:
            node_title = node.get('title', '未知')
            context_parts.append(f"## {node_title}\n{node_content}")

            if content_type == 'summary':
                logger.info(f"节点 {nid} 使用summary字段（无text字段）")
        else:
            context_parts.append(node_content)

    if not context_parts:
        logger.error(f"无法从任何节点提取内容，节点列表: {node_list}")
        return ""

    return "\n\n".join(context_parts)


def generate_answer(
    context: str,
    question: str,
    qa_model: str,
    api_key: str,
    api_base: str = "",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: Optional[int] = None,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    system_prompt: str = "",
    history_messages: List[Dict] = None
) -> str:
    """
    生成答案

    Args:
        context: 文档上下文
        question: 用户问题
        qa_model: 问答模型
        api_key: API密钥
        api_base: API基础URL
        temperature: 温度参数
        top_p: top_p参数
        max_tokens: 最大token数
        presence_penalty: 存在惩罚
        frequency_penalty: 频率惩罚
        system_prompt: 系统提示词
        history_messages: 历史消息列表

    Returns:
        生成的答案
    """
    # 构建提示词
    answer_prompt = build_answer_prompt(context, question, system_prompt)

    # 构建消息列表
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if history_messages:
        messages.extend(history_messages)

    messages.append({"role": "user", "content": answer_prompt})

    # 构建请求参数
    request_args = {
        "model": qa_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty
    }

    if max_tokens and max_tokens > 0:
        request_args["max_tokens"] = int(max_tokens)

    # 调用API生成答案
    client = OpenAI(api_key=api_key, base_url=api_base if api_base else None)

    logger.info(f"调用答案生成API: {qa_model}, temperature={temperature}")
    answer_response = client.chat.completions.create(**request_args)
    answer = answer_response.choices[0].message.content.strip()

    logger.info(f"答案生成完成，使用了 {answer_response.usage.total_tokens if hasattr(answer_response, 'usage') else 'N/A'} tokens")
    return answer


async def answer_question_async(
    question: str,
    doc_data: Dict,
    tree_search_model: str,
    qa_model: str,
    api_key: str,
    api_base: str = "",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: Optional[int] = None,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    system_prompt: str = "",
    history: List[Tuple[str, str]] = None,
    history_turns: int = 0,
    use_history_in_retrieval: bool = False,
    max_context_nodes: int = 0
) -> Dict:
    """
    异步回答问题（完整流程）

    Args:
        question: 用户问题
        doc_data: 文档数据（包含structure和doc_name）
        tree_search_model: 树搜索模型
        qa_model: 问答模型
        api_key: API密钥
        api_base: API基础URL
        temperature: 温度参数
        top_p: top_p参数
        max_tokens: 最大token数
        presence_penalty: 存在惩罚
        frequency_penalty: 频率惩罚
        system_prompt: 系统提示词
        history: 对话历史
        history_turns: 历史轮数
        use_history_in_retrieval: 是否在检索时使用历史
        max_context_nodes: 最大上下文节点数

    Returns:
        包含答案和元数据的字典
    """
    if not question:
        raise ValueError("问题不能为空")

    if not doc_data or "structure" not in doc_data:
        raise ValueError("文档数据无效")

    tree = doc_data["structure"]

    # 构建节点映射（用于快速查找节点内容）
    node_map = build_node_map(tree)

    # 构建历史文本（用于检索）
    history_text = ""
    if history and use_history_in_retrieval and history_turns > 0:
        history_text = build_history_text(history, history_turns)

    # 步骤1: 树搜索
    try:
        node_list, reasoning = await tree_search(
            tree=tree,
            question=question,
            tree_search_model=tree_search_model,
            api_key=api_key,
            api_base=api_base,
            history_text=history_text,
            node_map=node_map
        )
    except Exception as e:
        logger.error(f"树搜索失败: {e}")
        raise RuntimeError(f"树搜索失败: {e}")

    if not node_list:
        return {
            "answer": "未找到相关内容",
            "node_list": [],
            "reasoning": reasoning,
            "error": None
        }

    # 限制上下文节点数
    if max_context_nodes > 0 and len(node_list) > max_context_nodes:
        node_list = node_list[:max_context_nodes]
        logger.info(f"限制上下文节点数为 {max_context_nodes}")

    # 步骤2: 提取上下文
    context = extract_context_from_nodes(node_list, node_map, include_title=True)

    if not context:
        return {
            "answer": "找到相关节点，但无法提取内容",
            "node_list": node_list,
            "reasoning": reasoning,
            "error": None
        }

    # 步骤3: 生成答案
    try:
        # 构建历史消息（用于生成答案）
        history_messages = []
        if history and history_turns > 0:
            history_messages = build_history_messages(history[-history_turns:])

        answer = generate_answer(
            context=context,
            question=question,
            qa_model=qa_model,
            api_key=api_key,
            api_base=api_base,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            system_prompt=system_prompt,
            history_messages=history_messages
        )
    except Exception as e:
        logger.error(f"答案生成失败: {e}")
        raise RuntimeError(f"答案生成失败: {e}")

    return {
        "answer": answer,
        "node_list": node_list,
        "reasoning": reasoning,
        "context": context,
        "error": None
    }


def build_node_map(tree_nodes: List[Dict]) -> Dict:
    """
    构建节点ID到节点内容的映射

    Args:
        tree_nodes: 树结构节点列表

    Returns:
        节点ID到节点内容的映射字典
    """
    node_map = {}
    for node in tree_nodes:
        if 'node_id' in node:
            node_map[node['node_id']] = node
        if 'nodes' in node and node['nodes']:
            node_map.update(build_node_map(node['nodes']))
    return node_map


def format_answer_display(result: Dict, show_details: bool = True) -> str:
    """
    格式化答案显示

    Args:
        result: answer_question_async返回的结果
        show_details: 是否显示详细信息

    Returns:
        格式化的答案文本
    """
    if not show_details:
        return result["answer"]

    output = []

    # 检索到的节点
    node_list = result.get("node_list", [])
    if node_list:
        output.append(f"**检索到的节点**: {', '.join(node_list)}\n")

    # 推理过程
    reasoning = result.get("reasoning", "")
    if reasoning:
        output.append(f"**检索推理**:\n{reasoning}\n")

    # 答案
    answer = result.get("answer", "")
    output.append(f"**答案**:\n{answer}")

    return "\n\n".join(output)
