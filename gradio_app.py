import gradio as gr
import json
import os
import base64
import asyncio
from pathlib import Path
from datetime import datetime
from pageindex import page_index
import pageindex.utils as utils
from openai import OpenAI
import shutil
import fitz  # PyMuPDF for PDF page extraction
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import sys

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 存储上传PDF的目录
UPLOAD_DIR = Path("uploaded_pdfs")
RESULTS_DIR = Path("results")
IMAGES_DIR = Path("pdf_images")
CONFIG_FILE = Path("gradio_config.json")  # 配置文件
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)

# 全局变量存储当前加载的文档
current_doc_data = None
current_node_map = None
current_pdf_name = None
current_page_images = None
current_use_vl_mode = False

# 全局日志列表
api_logs = []

# UI 语言
DEFAULT_LANG = "zh"
current_ui_lang = DEFAULT_LANG

UI_TEXTS = {
    "zh": {
        "title": "PageIndex PDF问答系统",
        "subtitle": "使用 PageIndex 对 PDF 文档进行智能问答",
        "usage_title": "使用说明",
        "usage_steps": "\n".join([
            "1. **设置API配置**：在右侧设置 OpenAI API 信息，可保存以便下次使用",
            "2. **处理PDF**：上传新 PDF 或加载已处理的 PDF",
            "3. **提问**：在问答区域输入问题获取答案",
            "4. **查看日志**：在底部查看详细的 API 调用日志"
        ]),
        "pdf_section": "PDF处理",
        "api_section": "API设置",
        "qa_section": "问答区域",
        "chat_section": "对话",
        "logs_section": "API日志",
        "model_tips_title": "模型使用建议",
        "model_tips": "\n".join([
            "- **处理模型**：用于分析 PDF 结构和生成摘要，推荐使用 `gpt-4o` 或 `qwen2.5:72b`（纯文本模型）",
            "- **树检索模型**：用于找到相关节点，推荐使用 `gpt-4o-mini` 或 `qwen2.5:32b`（更快更便宜）",
            "- **答案生成模型**：用于生成最终答案，推荐使用 `gpt-4o` 或 `qwen2.5-vl:72b`（质量更高）",
            "",
            "**重要提示**：",
            "- **避免使用 VL 模型处理 PDF** - VL 模型是为图像设计的，处理纯文本 PDF 会很慢",
            "- **使用纯文本模型** - 如 `qwen2.5:72b`, `qwen2.5:32b`, `qwen3:235b` 等",
            "- **API 响应慢？** - 尝试更小的模型如 `qwen2.5:32b` 或 `qwen2.5:14b`"
        ]),
        "language_label": "语言",
        "upload_pdf": "上传PDF文件",
        "use_vl_mode": "使用VL模式（视觉语言模型）",
        "process_pdf": "处理PDF",
        "process_status": "处理状态",
        "progress_log": "实时进度日志",
        "progress_placeholder": "处理进度将在这里实时显示...",
        "processed_pdf": "选择已处理的PDF",
        "refresh_list": "刷新列表",
        "load_pdf": "加载选中的PDF",
        "load_status": "加载状态",
        "api_base": "API Base URL（可选）",
        "api_base_placeholder": "例如：https://api.openai.com/v1",
        "api_key": "API Key",
        "api_key_placeholder": "输入你的OpenAI API Key",
        "process_model": "处理模型",
        "process_model_placeholder": "用于处理PDF的模型",
        "tree_model": "树检索模型",
        "tree_model_placeholder": "用于树搜索的模型（推荐：gpt-4o-mini）",
        "qa_model": "答案生成模型",
        "qa_model_placeholder": "用于生成答案的模型",
        "save_config": "保存配置",
        "load_config": "加载配置",
        "config_status": "配置状态",
        "question_label": "输入你的问题",
        "question_placeholder": "例如：这个文档的主要内容是什么？",
        "temperature": "Temperature（答案创造性）",
        "ask_btn": "提问",
        "clear_chat": "清空对话",
        "advanced_params": "对话参数设置",
        "system_prompt": "系统提示词（可选）",
        "system_prompt_placeholder": "例如：你是一个严谨的学术助理，回答时引用文档内容。",
        "answer_language": "回答语言",
        "history_turns": "历史轮次",
        "use_history_in_retrieval": "检索时使用历史上下文",
        "max_context_nodes": "最多使用节点数",
        "show_retrieval_details": "显示检索与推理详情",
        "max_tokens": "最大输出 Tokens",
        "top_p": "Top-p",
        "presence_penalty": "Presence Penalty",
        "frequency_penalty": "Frequency Penalty",
        "clear_logs": "清空日志",
        "log_label": "实时API日志",
        "log_placeholder": "API调用日志将在这里显示...",
        "mode_vision": "视觉模式",
        "mode_text": "文本模式",
        "label_nodes": "检索到的节点",
        "label_reasoning": "推理过程",
        "label_answer": "答案",
        "label_mode": "模式"
    },
    "en": {
        "title": "PageIndex PDF Q&A",
        "subtitle": "Use PageIndex for intelligent PDF question answering",
        "usage_title": "How to Use",
        "usage_steps": "\n".join([
            "1. **Set API config**: Fill in OpenAI API settings on the right; you can save them",
            "2. **Process PDF**: Upload a new PDF or load a processed one",
            "3. **Ask questions**: Enter a question in the Q&A area",
            "4. **View logs**: Check detailed API logs at the bottom"
        ]),
        "pdf_section": "PDF Processing",
        "api_section": "API Settings",
        "qa_section": "Q&A",
        "chat_section": "Conversation",
        "logs_section": "API Logs",
        "model_tips_title": "Model Tips",
        "model_tips": "\n".join([
            "- **Processing model**: For parsing PDF structure and summaries; recommend `gpt-4o` or `qwen2.5:72b` (text models)",
            "- **Tree search model**: For finding relevant nodes; recommend `gpt-4o-mini` or `qwen2.5:32b` (faster/cheaper)",
            "- **Answer model**: For final answers; recommend `gpt-4o` or `qwen2.5-vl:72b` (higher quality)",
            "",
            "**Important**:",
            "- **Avoid VL models for PDF parsing** - VL models are optimized for images and can be slow on text PDFs",
            "- **Use text-only models** - such as `qwen2.5:72b`, `qwen2.5:32b`, `qwen3:235b`",
            "- **Slow API response?** - Try smaller models like `qwen2.5:32b` or `qwen2.5:14b`"
        ]),
        "language_label": "Language",
        "upload_pdf": "Upload PDF",
        "use_vl_mode": "Use VL mode (vision-language model)",
        "process_pdf": "Process PDF",
        "process_status": "Processing status",
        "progress_log": "Live progress log",
        "progress_placeholder": "Progress updates will appear here...",
        "processed_pdf": "Select processed PDF",
        "refresh_list": "Refresh list",
        "load_pdf": "Load selected PDF",
        "load_status": "Load status",
        "api_base": "API Base URL (optional)",
        "api_base_placeholder": "e.g., https://api.openai.com/v1",
        "api_key": "API Key",
        "api_key_placeholder": "Enter your OpenAI API Key",
        "process_model": "Processing model",
        "process_model_placeholder": "Model for PDF processing",
        "tree_model": "Tree search model",
        "tree_model_placeholder": "Model for tree search (recommended: gpt-4o-mini)",
        "qa_model": "Answer model",
        "qa_model_placeholder": "Model for final answer generation",
        "save_config": "Save config",
        "load_config": "Load config",
        "config_status": "Config status",
        "question_label": "Your question",
        "question_placeholder": "Example: What is the main topic of this document?",
        "temperature": "Temperature (creativity)",
        "ask_btn": "Ask",
        "clear_chat": "Clear chat",
        "advanced_params": "Chat parameters",
        "system_prompt": "System prompt (optional)",
        "system_prompt_placeholder": "Example: You are a rigorous academic assistant. Cite document content.",
        "answer_language": "Answer language",
        "history_turns": "History turns",
        "use_history_in_retrieval": "Use history for retrieval",
        "max_context_nodes": "Max context nodes",
        "show_retrieval_details": "Show retrieval & reasoning details",
        "max_tokens": "Max output tokens",
        "top_p": "Top-p",
        "presence_penalty": "Presence Penalty",
        "frequency_penalty": "Frequency Penalty",
        "clear_logs": "Clear logs",
        "log_label": "Live API logs",
        "log_placeholder": "API call logs will appear here...",
        "mode_vision": "Vision mode",
        "mode_text": "Text mode",
        "label_nodes": "Retrieved nodes",
        "label_reasoning": "Reasoning",
        "label_answer": "Answer",
        "label_mode": "Mode"
    }
}

def tr(lang, zh_text, en_text):
    return en_text if lang == "en" else zh_text

def get_text(lang):
    return UI_TEXTS.get(lang, UI_TEXTS["zh"])

def render_header(lang):
    text = get_text(lang)
    return f"# {text['title']}\n\n{text['subtitle']}"

def render_usage(lang):
    text = get_text(lang)
    return f"## {text['usage_title']}\n{text['usage_steps']}"

def render_model_tips(lang):
    text = get_text(lang)
    return f"{text['model_tips_title']}:\n{text['model_tips']}"

def get_answer_language_choices(lang):
    if lang == "en":
        return [("Auto", "auto"), ("Chinese", "zh"), ("English", "en")]
    return [("自动", "auto"), ("中文", "zh"), ("英文", "en")]

def build_language_instruction(answer_language, lang):
    if answer_language == "zh":
        return "请用中文回答。"
    if answer_language == "en":
        return "Please answer in English."
    return ""

def build_history_text(history, lang):
    if not history:
        return ""
    user_label = "用户" if lang == "zh" else "User"
    assistant_label = "助手" if lang == "zh" else "Assistant"
    lines = []
    for user_msg, assistant_msg in history:
        if user_msg:
            lines.append(f"{user_label}: {user_msg}")
        if assistant_msg:
            lines.append(f"{assistant_label}: {assistant_msg}")
    return "\n".join(lines)

def build_history_messages(history):
    messages = []
    for user_msg, assistant_msg in history:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            messages.append({"role": "assistant", "content": assistant_msg})
    return messages

def build_search_prompt(lang, tree_without_text, question, history_text):
    history_block = ""
    if history_text:
        history_label = "对话上下文" if lang == "zh" else "Conversation context"
        history_block = f"\n\n{history_label}:\n{history_text}"
    if lang == "en":
        return f"""You are a professional document retrieval assistant. Given a document hierarchy, identify which nodes contain information relevant to the question.

Document structure:
{json.dumps(tree_without_text, indent=2, ensure_ascii=False)}{history_block}

User question: {question}

Return JSON only:
{{
    "reasoning": "your reasoning",
    "node_list": ["node_id_1", "node_id_2", ...]
}}"""
    return f"""你是一个专业的文档检索助手。我有一个文档的层次结构，你需要找出哪些节点包含回答问题所需的信息。

文档结构:
{json.dumps(tree_without_text, indent=2, ensure_ascii=False)}{history_block}

用户问题: {question}

请分析这个问题，并返回包含相关信息的节点ID列表。返回JSON格式:
{{
    "reasoning": "你的分析过程",
    "node_list": ["node_id_1", "node_id_2", ...]
}}

只返回JSON，不要其他内容。"""

def build_answer_prompt(lang, context, question, answer_language):
    language_hint = build_language_instruction(answer_language, lang)
    if lang == "en":
        base_prompt = f"""Answer the question based on the following document excerpts:

{context}

Question: {question}

Provide a clear, detailed answer. If the document lacks the information, say so explicitly."""
        if language_hint:
            base_prompt += f"\n\n{language_hint}"
        return base_prompt
    base_prompt = f"""基于以下文档内容回答问题:

{context}

问题: {question}

请给出详细的答案，如果文档中没有相关信息，请明确说明。"""
    if language_hint:
        base_prompt += f"\n\n{language_hint}"
    return base_prompt

def build_vlm_prompt(lang, question, answer_language):
    language_hint = build_language_instruction(answer_language, lang)
    if lang == "en":
        base_prompt = f"""Answer the question based on the images of the document pages as context.

Question: {question}

Provide a clear, concise answer based only on the context provided."""
        if language_hint:
            base_prompt += f"\n\n{language_hint}"
        return base_prompt
    base_prompt = f"""基于文档页面图片的上下文回答问题。

问题: {question}

请根据提供的上下文给出清晰简洁的答案。"""
    if language_hint:
        base_prompt += f"\n\n{language_hint}"
    return base_prompt

def format_chat_reply(lang, mode_label, node_list, reasoning, answer, show_details):
    if not show_details:
        return answer
    text = get_text(lang)
    nodes_text = ", ".join(node_list) if node_list else "-"
    reasoning_text = reasoning or "-"
    return (
        f"**{text['label_mode']}**: {mode_label}\n\n"
        f"**{text['label_nodes']}**:\n{nodes_text}\n\n"
        f"**{text['label_reasoning']}**:\n{reasoning_text}\n\n"
        f"**{text['label_answer']}**:\n{answer}"
    )

CUSTOM_CSS = """
#app-header {
  margin-bottom: 0.25rem;
}
#chatbot {
  border: 1px solid #e6e2d7;
  border-radius: 14px;
  background: linear-gradient(180deg, #f8f4ec 0%, #fdfbf6 100%);
  padding: 6px;
}
#chatbot .message {
  border-radius: 12px;
  padding: 8px 12px;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06);
}
#chatbot .message.user {
  background: #e7f0ff;
  color: #0b1b2b;
}
#chatbot .message.bot {
  background: #fff3d6;
  color: #3a2a00;
}
"""

def apply_language(lang):
    """更新界面语言"""
    global current_ui_lang
    current_ui_lang = lang
    text = get_text(lang)
    return (
        gr.update(label=text["language_label"]),
        gr.update(value=render_header(lang)),
        gr.update(value=render_usage(lang)),
        gr.update(value=f"## {text['pdf_section']}"),
        gr.update(label=text["upload_pdf"]),
        gr.update(label=text["use_vl_mode"]),
        gr.update(value=text["process_pdf"]),
        gr.update(label=text["process_status"]),
        gr.update(label=text["progress_log"], placeholder=text["progress_placeholder"]),
        gr.update(label=text["processed_pdf"]),
        gr.update(value=text["refresh_list"]),
        gr.update(value=text["load_pdf"]),
        gr.update(label=text["load_status"]),
        gr.update(value=f"## {text['api_section']}"),
        gr.update(label=text["api_base"], placeholder=text["api_base_placeholder"]),
        gr.update(label=text["api_key"], placeholder=text["api_key_placeholder"]),
        gr.update(label=text["process_model"], placeholder=text["process_model_placeholder"]),
        gr.update(label=text["tree_model"], placeholder=text["tree_model_placeholder"]),
        gr.update(label=text["qa_model"], placeholder=text["qa_model_placeholder"]),
        gr.update(value=render_model_tips(lang)),
        gr.update(value=text["save_config"]),
        gr.update(value=text["load_config"]),
        gr.update(label=text["config_status"]),
        gr.update(value=f"## {text['qa_section']}"),
        gr.update(label=text["question_label"], placeholder=text["question_placeholder"]),
        gr.update(label=text["temperature"]),
        gr.update(value=text["ask_btn"]),
        gr.update(value=f"## {text['chat_section']}"),
        gr.update(value=text["clear_chat"]),
        gr.update(label=text["advanced_params"]),
        gr.update(label=text["system_prompt"], placeholder=text["system_prompt_placeholder"]),
        gr.update(label=text["answer_language"], choices=get_answer_language_choices(lang)),
        gr.update(label=text["history_turns"]),
        gr.update(label=text["use_history_in_retrieval"]),
        gr.update(label=text["max_context_nodes"]),
        gr.update(label=text["show_retrieval_details"]),
        gr.update(label=text["max_tokens"]),
        gr.update(label=text["top_p"]),
        gr.update(label=text["presence_penalty"]),
        gr.update(label=text["frequency_penalty"]),
        gr.update(value=f"## {text['logs_section']}"),
        gr.update(value=text["clear_logs"]),
        gr.update(label=text["log_label"], placeholder=text["log_placeholder"])
    )

def clear_chat():
    return [], []

def save_config(api_base, api_key, model, tree_search_model, qa_model, lang="zh"):
    """保存配置到本地文件"""
    config = {
        "api_base": api_base,
        "api_key": api_key,
        "model": model,
        "tree_search_model": tree_search_model,
        "qa_model": qa_model
    }
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        logger.info("配置已保存")
        return tr(lang, "✅ 配置已保存", "✅ Config saved")
    except Exception as e:
        logger.error(f"保存配置失败: {e}")
        return tr(lang, f"❌ 保存配置失败: {str(e)}", f"❌ Save failed: {str(e)}")

def load_config(lang="zh"):
    """从本地文件加载配置"""
    if not CONFIG_FILE.exists():
        logger.info("配置文件不存在，使用默认值")
        return "", "", "gpt-4o", "gpt-4o-mini", "gpt-4o", tr(lang, "ℹ️ 未找到保存的配置", "ℹ️ No saved config found")
    
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
        logger.info("配置已加载")
        return (
            config.get("api_base", ""),
            config.get("api_key", ""),
            config.get("model", "gpt-4o"),
            config.get("tree_search_model", "gpt-4o-mini"),
            config.get("qa_model", "gpt-4o"),
            tr(lang, "✅ 配置已加载", "✅ Config loaded")
        )
    except Exception as e:
        logger.error(f"加载配置失败: {e}")
        return "", "", "gpt-4o", "gpt-4o-mini", "gpt-4o", tr(lang, f"❌ 加载配置失败: {str(e)}", f"❌ Load failed: {str(e)}")

def add_api_log(log_type, message, details=None):
    """添加API日志"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] [{log_type}] {message}"
    if details:
        details_label = "Details" if current_ui_lang == "en" else "详细信息"
        log_entry += f"\n{details_label}: {details}"
    api_logs.append(log_entry)
    logger.info(f"{log_type}: {message}")
    return "\n\n".join(api_logs[-20:])  # 只保留最近20条日志

def clear_api_logs():
    """清空API日志"""
    global api_logs
    api_logs = []
    logger.info("日志已清空")
    return ""

def extract_single_page_image(pdf_path, page_number, output_dir):
    """提取单个页面图片（用于并行处理）"""
    pdf_document = fitz.open(pdf_path)
    page = pdf_document.load_page(page_number)
    # 转换页面为图片（2倍缩放提高质量）
    mat = fitz.Matrix(2.0, 2.0)
    pix = page.get_pixmap(matrix=mat)
    img_data = pix.tobytes("jpeg")
    image_path = os.path.join(output_dir, f"page_{page_number + 1}.jpg")
    with open(image_path, "wb") as image_file:
        image_file.write(img_data)
    pdf_document.close()
    return page_number + 1, image_path

def extract_pdf_page_images(pdf_path, output_dir, max_workers=8):
    """从 PDF 提取页面图片（并行处理）"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 先获取总页数
    pdf_document = fitz.open(pdf_path)
    total_pages = len(pdf_document)
    pdf_document.close()
    
    page_images = {}
    
    # 使用线程池并行提取图片
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(extract_single_page_image, pdf_path, page_num, output_dir)
            for page_num in range(total_pages)
        ]
        
        for future in as_completed(futures):
            page_num, image_path = future.result()
            page_images[page_num] = image_path
    
    return page_images

def get_page_images_for_nodes(node_list, node_map, page_images):
    """根据检索到的节点获取对应的页面图片"""
    image_paths = []
    seen_pages = set()
    
    logger.info(f"开始获取 {len(node_list)} 个节点的页面图片")
    logger.info(f"page_images 包含 {len(page_images)} 个页面")
    logger.info(f"page_images 的键类型示例: {type(list(page_images.keys())[0]) if page_images else 'N/A'}")
    
    for node_id in node_list:
        if node_id not in node_map:
            logger.warning(f"节点 {node_id} 不在 node_map 中")
            continue
        node_info = node_map[node_id]
        
        # 检查节点是否有页面范围信息
        if 'start_index' not in node_info or 'end_index' not in node_info:
            logger.warning(f"节点 {node_id} 缺少 start_index 或 end_index")
            continue
        
        start_idx = node_info['start_index']
        end_idx = node_info['end_index']
        logger.debug(f"节点 {node_id}: 页面范围 {start_idx}-{end_idx}")
        
        for page_num in range(start_idx, end_idx + 1):
            if page_num not in seen_pages and page_num in page_images:
                image_paths.append(page_images[page_num])
                seen_pages.add(page_num)
                logger.debug(f"添加页面 {page_num} 的图片")
            elif page_num not in page_images:
                logger.debug(f"页面 {page_num} 的图片不存在于 page_images 中")
    
    logger.info(f"共获取 {len(image_paths)} 张页面图片")
    return image_paths

async def call_vlm_with_images(
    client,
    prompt,
    image_paths,
    model,
    temperature=0,
    top_p=1,
    max_tokens=None,
    presence_penalty=0,
    frequency_penalty=0,
    messages_prefix=None
):
    """调用支持图片的 VLM"""
    content = [{"type": "text", "text": prompt}]
    
    for image_path in image_paths:
        if os.path.exists(image_path):
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_data}"
                    }
                })
    
    messages = []
    if messages_prefix:
        messages.extend(messages_prefix)
    messages.append({"role": "user", "content": content})
    request_args = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty
    }
    if max_tokens:
        request_args["max_tokens"] = int(max_tokens)
    response = await client.chat.completions.create(**request_args)
    return response.choices[0].message.content.strip()

def get_processed_pdfs():
    """获取已处理的PDF列表"""
    if not RESULTS_DIR.exists():
        return []
    
    json_files = list(RESULTS_DIR.glob("*_structure.json"))
    pdf_names = [f.stem.replace("_structure", "") for f in json_files]
    return pdf_names

def process_pdf(pdf_file, api_base, api_key, model, use_vl_mode, lang, progress=gr.Progress()):
    """处理上传的PDF文件"""
    t = lambda zh, en: tr(lang, zh, en)
    if pdf_file is None:
        yield t("请先上传PDF文件", "Please upload a PDF file first"), None, gr.update(choices=get_processed_pdfs()), "", add_api_log("ERROR", t("未上传PDF文件", "PDF file not uploaded"))
        return
    
    if not api_key:
        yield t("请设置OpenAI API Key", "Please set an OpenAI API Key"), None, gr.update(choices=get_processed_pdfs()), "", add_api_log("ERROR", t("未设置API Key", "API key not set"))
        return
    
    try:
        # 记录开始处理
        log_msg = add_api_log("INFO", f"开始处理PDF: {Path(pdf_file.name).name}", f"模型: {model}, VL模式: {use_vl_mode}")
        
        # 初始状态
        detailed_status = ["开始处理PDF..."]
        yield "🔄 开始处理PDF...", None, gr.update(), "\n".join(detailed_status), log_msg
        progress(0, desc="开始处理PDF...")
        
        # 保存上传的文件
        pdf_path = UPLOAD_DIR / Path(pdf_file.name).name
        shutil.copy(pdf_file.name, pdf_path)
        
        pdf_name = pdf_path.stem
        output_file = RESULTS_DIR / f"{pdf_name}_structure.json"
        
        # 检查是否已经处理过
        if output_file.exists():
            detailed_status.append(f"文件 {pdf_name} 已经处理过，可以直接使用")
            log_msg = add_api_log("INFO", f"文件 {pdf_name} 已经处理过")
            yield f"文件 {pdf_name} 已经处理过，可以直接使用", str(output_file), gr.update(choices=get_processed_pdfs()), "\n".join(detailed_status), log_msg
            return
        
        yield f"📝 正在解析 {pdf_name}...", None, gr.update(), "\n".join(detailed_status), log_msg
        progress(0.05, desc="解析PDF结构...")
        
        # 导入必要的模块
        from pageindex.utils import get_page_tokens, set_api_config
        from pageindex.page_index import tree_parser, write_node_id, add_node_text, generate_summaries_for_structure, JsonLogger
        from pageindex.page_index import ConfigLoader
        import asyncio
        
        # 设置API配置
        log_msg = add_api_log("API", "设置API配置", f"Base URL: {api_base or '默认'}, Model: {model}")
        set_api_config(api_key=api_key, api_base=api_base if api_base else None)
        
        # 创建配置对象
        user_opt = {
            'model': model,
            'if_add_node_summary': 'yes',
            'if_add_node_text': 'yes',
            'if_add_node_id': 'yes',
            'if_add_doc_description': 'no',
            'show_progress': 'yes',
            'api_key': api_key,
            'api_base': api_base if api_base else None
        }
        opt = ConfigLoader().load(user_opt)
        
        logger_obj = JsonLogger(str(pdf_path))
        
        # 步骤1: 解析PDF
        detailed_status.append("正在解析PDF文件...")
        log_msg = add_api_log("PROCESS", "开始解析PDF文件")
        yield f"📄 正在解析PDF文件...", None, gr.update(), "\n".join(detailed_status), log_msg
        progress(0.1, desc="解析PDF文件...")
        
        page_list = get_page_tokens(str(pdf_path), model=opt.model, show_progress=False)
        detailed_status.append(f"✓ PDF解析完成，共 {len(page_list)} 页")
        log_msg = add_api_log("PROCESS", f"PDF解析完成，共 {len(page_list)} 页")
        yield f"📄 PDF解析完成，共 {len(page_list)} 页", None, gr.update(), "\n".join(detailed_status), log_msg
        progress(0.2, desc="PDF解析完成")
        
        # 步骤2: 生成结构树（异步）
        detailed_status.append("正在生成文档结构树...")
        detailed_status.append("⚠️ 注意：如果文档有复杂目录，这一步可能需要较长时间（1-5分钟）")
        log_msg = add_api_log("API", "调用API生成文档结构树", f"使用模型: {opt.model}, 文档页数: {len(page_list)}")
        yield f"🌳 正在生成文档结构树...\n⚠️ 复杂目录可能需要1-5分钟", None, gr.update(), "\n".join(detailed_status), log_msg
        progress(0.25, desc="生成文档结构树...")
        
        async def get_structure():
            return await tree_parser(page_list, opt, doc=str(pdf_path), logger=logger_obj)
        
        structure = asyncio.run(get_structure())
        detailed_status.append("✓ 结构树生成完成")
        log_msg = add_api_log("API", "结构树生成完成")
        yield f"🌳 结构树生成完成", None, gr.update(), "\n".join(detailed_status), log_msg
        progress(0.5, desc="结构树生成完成")
        
        # 步骤3: 添加节点ID
        if opt.if_add_node_id == 'yes':
            detailed_status.append("正在添加节点ID...")
            log_msg = add_api_log("PROCESS", "添加节点ID")
            yield f"🏷️ 正在添加节点ID...", None, gr.update(), "\n".join(detailed_status), log_msg
            progress(0.55, desc="添加节点ID...")
            
            write_node_id(structure)
            detailed_status.append("✓ 节点ID添加完成")
            log_msg = add_api_log("PROCESS", "节点ID添加完成")
            yield f"🏷️ 节点ID添加完成", None, gr.update(), "\n".join(detailed_status), log_msg
            progress(0.6, desc="节点ID添加完成")
        
        # 步骤4: 添加节点文本
        if opt.if_add_node_text == 'yes':
            detailed_status.append("正在提取节点文本...")
            log_msg = add_api_log("PROCESS", "提取节点文本")
            yield f"📝 正在提取节点文本...", None, gr.update(), "\n".join(detailed_status), log_msg
            progress(0.65, desc="提取节点文本...")
            
            add_node_text(structure, page_list)
            detailed_status.append("✓ 节点文本提取完成")
            log_msg = add_api_log("PROCESS", "节点文本提取完成")
            yield f"📝 节点文本提取完成", None, gr.update(), "\n".join(detailed_status), log_msg
            progress(0.7, desc="节点文本提取完成")
        
        # 步骤5: 生成节点摘要（异步）
        if opt.if_add_node_summary == 'yes':
            detailed_status.append("正在生成节点摘要（这可能需要一些时间）...")
            log_msg = add_api_log("API", "调用API生成节点摘要", f"使用模型: {opt.model}")
            yield f"🤖 正在生成节点摘要...", None, gr.update(), "\n".join(detailed_status), log_msg
            progress(0.75, desc="生成节点摘要...")
            
            async def get_summaries():
                await generate_summaries_for_structure(structure, model=opt.model, show_progress=False)
            
            asyncio.run(get_summaries())
            detailed_status.append("✓ 节点摘要生成完成")
            log_msg = add_api_log("API", "节点摘要生成完成")
            yield f"🤖 节点摘要生成完成", None, gr.update(), "\n".join(detailed_status), log_msg
            progress(0.85, desc="节点摘要生成完成")
        
        # 构建结果
        result = {
            'doc_name': pdf_name,
            'structure': structure,
        }
        
        # 步骤6: 如果是 VL 模式，提取页面图片
        if use_vl_mode:
            detailed_status.append("正在提取页面图片...")
            log_msg = add_api_log("PROCESS", "提取页面图片（VL模式）")
            yield f"📸 正在提取页面图片...", None, gr.update(), "\n".join(detailed_status), log_msg
            progress(0.9, desc="提取页面图片...")
            
            images_output_dir = IMAGES_DIR / pdf_name
            page_images = extract_pdf_page_images(str(pdf_path), str(images_output_dir))
            
            # 保存图片路径信息
            images_info = {
                "pdf_name": pdf_name,
                "total_pages": len(page_images),
                "page_images": page_images
            }
            images_info_file = IMAGES_DIR / f"{pdf_name}_images.json"
            with open(images_info_file, 'w', encoding='utf-8') as f:
                json.dump(images_info, f, indent=2, ensure_ascii=False)
            
            # 在结果中标记为 VL 模式
            result["is_vl_mode"] = True
            result["images_info_file"] = str(images_info_file)
            detailed_status.append(f"✓ 已提取 {len(page_images)} 页图片")
            log_msg = add_api_log("PROCESS", f"已提取 {len(page_images)} 页图片")
            yield f"📸 已提取 {len(page_images)} 页图片", None, gr.update(), "\n".join(detailed_status), log_msg
        else:
            result["is_vl_mode"] = False
        
        # 步骤7: 保存结果
        detailed_status.append("正在保存结果...")
        log_msg = add_api_log("PROCESS", "保存结果到文件")
        yield f"💾 正在保存结果...", None, gr.update(), "\n".join(detailed_status), log_msg
        progress(0.95, desc="保存结果...")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        detailed_status.append("✓ 结果保存完成")
        log_msg = add_api_log("SUCCESS", f"PDF处理完成: {pdf_name}", f"文件: {output_file}")
        progress(1.0, desc="完成!")
        
        # 最终输出
        final_status = "\n".join(detailed_status[-5:]) if detailed_status else "处理完成"
        full_log = "\n".join(detailed_status)
        yield (
            f"🎉 PDF处理完成！\n\n保存至: {output_file}\n\n最近进度:\n{final_status}",
            str(output_file),
            gr.update(choices=get_processed_pdfs()),
            full_log,
            log_msg
        )
        
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        error_log = f"处理失败: {str(e)}\n\n详细信息:\n{error_detail}"
        detailed_status.append(f"❌ 错误: {str(e)}")
        log_msg = add_api_log("ERROR", f"处理失败: {str(e)}", error_detail)
        yield error_log, None, gr.update(choices=get_processed_pdfs()), "\n".join(detailed_status), log_msg

def load_processed_pdf(pdf_name, lang):
    """加载已处理的PDF"""
    global current_doc_data, current_node_map, current_pdf_name, current_page_images, current_use_vl_mode
    t = lambda zh, en: tr(lang, zh, en)

    if not pdf_name:
        return t("请选择一个已处理的PDF", "Please select a processed PDF")

    try:
        json_file = RESULTS_DIR / f"{pdf_name}_structure.json"

        if not json_file.exists():
            return t(f"找不到文件: {json_file}", f"File not found: {json_file}")

        with open(json_file, 'r', encoding='utf-8') as f:
            current_doc_data = json.load(f)

        tree = current_doc_data.get("structure", [])
        # 创建节点映射
        current_node_map = utils.create_node_mapping(tree)
        current_pdf_name = pdf_name

        # 检查是否为 VL 模式并加载图片
        current_use_vl_mode = current_doc_data.get("is_vl_mode", False)
        if current_use_vl_mode:
            images_info_file = IMAGES_DIR / f"{pdf_name}_images.json"
            if images_info_file.exists():
                with open(images_info_file, 'r', encoding='utf-8') as f:
                    images_info = json.load(f)
                # 将JSON中的字符串键转换为整数（JSON会将整数键转换为字符串）
                page_images_raw = images_info.get("page_images", {})
                current_page_images = {int(k): v for k, v in page_images_raw.items()}
                logger.info(f"加载了 {len(current_page_images)} 张页面图片")

                # 诊断信息：检查节点的页面范围
                sample_nodes = list(current_node_map.values())[:3]
                diagnostic_info = t("\n\n诊断信息:", "\n\nDiagnostics:")
                diagnostic_info += t(
                    f"\n图片页码范围: {min(current_page_images.keys())} - {max(current_page_images.keys())}",
                    f"\nImage page range: {min(current_page_images.keys())} - {max(current_page_images.keys())}"
                )
                diagnostic_info += t("\n前3个节点的页面范围:", "\nPage ranges for first 3 nodes:")
                for i, node in enumerate(sample_nodes, 1):
                    start = node.get('start_index', 'N/A')
                    end = node.get('end_index', 'N/A')
                    title = node.get('title', t('未命名', 'Untitled'))[:30]
                    diagnostic_info += f"\n  {i}. {title}: [{start}, {end}]"

                mode_info = t(
                    f"\n模式: 视觉增强\n已加载 {len(current_page_images)} 张页面图片{diagnostic_info}",
                    f"\nMode: Vision\nLoaded {len(current_page_images)} page images{diagnostic_info}"
                )
            else:
                current_page_images = {}
                mode_info = t("\n模式: 文本 (图片文件未找到)", "\nMode: Text (image files not found)")
        else:
            current_page_images = {}
            mode_info = t("\n模式: 文本", "\nMode: Text")

        return t(
            f"成功加载: {pdf_name}\n节点数量: {len(current_node_map)}{mode_info}",
            f"Loaded: {pdf_name}\nNode count: {len(current_node_map)}{mode_info}"
        )

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        logger.error(f"加载失败: {error_detail}")
        return t(
            f"加载失败: {str(e)}\n\n{error_detail}",
            f"Load failed: {str(e)}\n\n{error_detail}"
        )

async def answer_question(
    question,
    chat_history,
    model_history,
    api_base,
    api_key,
    tree_search_model,
    qa_model,
    temperature,
    top_p,
    max_tokens,
    presence_penalty,
    frequency_penalty,
    system_prompt,
    history_turns,
    use_history_in_retrieval,
    max_context_nodes,
    show_retrieval_details,
    answer_language,
    lang
):
    """基于已加载的PDF回答问题（支持 vision 模式）"""
    global current_doc_data, current_node_map, current_pdf_name, current_page_images, current_use_vl_mode
    t = lambda zh, en: tr(lang, zh, en)

    chat_history = chat_history or []
    model_history = model_history or []

    if not question:
        error_msg = t("请输入问题", "Please enter a question")
        log_msg = add_api_log("ERROR", error_msg)
        return chat_history, model_history, log_msg, gr.update(value=question)

    if current_doc_data is None:
        error_msg = t("请先加载或处理一个PDF文档", "Please load or process a PDF document first")
        log_msg = add_api_log("ERROR", error_msg)
        updated_chat = chat_history + [(question, error_msg)] if question else chat_history
        return updated_chat, model_history, log_msg, gr.update(value=question)

    if not api_key:
        error_msg = t("请设置OpenAI API Key", "Please set an OpenAI API Key")
        log_msg = add_api_log("ERROR", error_msg)
        updated_chat = chat_history + [(question, error_msg)] if question else chat_history
        return updated_chat, model_history, log_msg, gr.update(value=question)

    try:
        try:
            history_turns = int(history_turns)
        except Exception:
            history_turns = 0

        history_for_prompt = model_history[-history_turns:] if history_turns > 0 else []
        history_text = build_history_text(history_for_prompt, lang) if use_history_in_retrieval else ""

        log_msg = add_api_log(
            "QUERY",
            t("开始回答问题", "Start answering question"),
            t(
                f"问题: {question}\n树检索模型: {tree_search_model}\n答案模型: {qa_model}\n文档: {current_pdf_name}",
                f"Question: {question}\nTree model: {tree_search_model}\nAnswer model: {qa_model}\nDocument: {current_pdf_name}"
            )
        )
        # 初始化 OpenAI 客户端（使用异步客户端以支持图片上传）
        openai_client = OpenAI(
            api_key=api_key,
            base_url=api_base if api_base else None
        )
        tree = current_doc_data.get("structure", [])
        tree_without_text = utils.remove_fields(tree.copy(), fields=['text'])

        # 构建树搜索prompt
        search_prompt = build_search_prompt(lang, tree_without_text, question, history_text)

        # 树搜索
        log_msg = add_api_log("API", t("调用API进行树搜索", "Calling API for tree search"), t(f"模型: {tree_search_model}, Temperature: 0", f"Model: {tree_search_model}, Temperature: 0"))
        search_response = openai_client.chat.completions.create(
            model=tree_search_model,
            messages=[{"role": "user", "content": search_prompt}],
            temperature=0
        )
        tokens_used = search_response.usage.total_tokens if hasattr(search_response, 'usage') else 'N/A'
        log_msg = add_api_log("API", t("树搜索完成", "Tree search completed"), t(f"Tokens使用: {tokens_used}", f"Tokens used: {tokens_used}"))

        search_content = search_response.choices[0].message.content.strip()

        # 提取JSON（移除可能的markdown代码块标记）
        if search_content.startswith("```json"):
            search_content = search_content[7:]
        if search_content.startswith("```"):
            search_content = search_content[3:]
        if search_content.endswith("```"):
            search_content = search_content[:-3]
        search_content = search_content.strip()

        try:
            tree_search_result = json.loads(search_content)
        except Exception as parse_error:
            log_msg = add_api_log("ERROR", t("树搜索结果解析失败", "Failed to parse tree search result"), str(parse_error))
            return chat_history, model_history, log_msg, gr.update(value=question)

        # 提取内容
        node_list = tree_search_result.get("node_list", [])
        deduped = []
        seen = set()
        for node_id in node_list:
            if node_id in seen:
                continue
            seen.add(node_id)
            deduped.append(node_id)
        node_list = deduped

        try:
            max_context_nodes = int(max_context_nodes)
        except Exception:
            max_context_nodes = 0
        if max_context_nodes > 0:
            node_list = node_list[:max_context_nodes]

        log_msg = add_api_log(
            "SEARCH",
            t(f"检索到 {len(node_list)} 个相关节点", f"Retrieved {len(node_list)} relevant nodes"),
            t(f"节点: {', '.join(node_list)}", f"Nodes: {', '.join(node_list)}")
        )
        if not node_list:
            not_found = t("未找到相关内容", "No relevant content found")
            log_msg = add_api_log("WARNING", not_found)
            updated_chat = chat_history + [(question, not_found)]
            updated_model = model_history + [(question, not_found)]
            return updated_chat, updated_model, log_msg, gr.update(value="")

        history_messages = build_history_messages(history_for_prompt)
        messages_prefix = []
        if system_prompt:
            messages_prefix.append({"role": "system", "content": system_prompt})
        messages_prefix.extend(history_messages)

        # 根据 VL 模式选择不同的回答方式
        if current_use_vl_mode and current_page_images:
            # VL 模式：使用图片作为上下文
            retrieved_page_images = get_page_images_for_nodes(node_list, current_node_map, current_page_images)

            if not retrieved_page_images:
                error_detail = t(
                    f"检索到 {len(node_list)} 个节点，但未能找到对应的页面图片。\n",
                    f"Retrieved {len(node_list)} nodes, but no matching page images were found.\n"
                )
                error_detail += t(
                    f"可用页面图片: {len(current_page_images)} 张\n",
                    f"Available page images: {len(current_page_images)}\n"
                )
                error_detail += t(
                    f"节点列表: {', '.join(node_list[:5])}{'...' if len(node_list) > 5 else ''}\n",
                    f"Node list: {', '.join(node_list[:5])}{'...' if len(node_list) > 5 else ''}\n"
                )
                # 检查第一个节点的详细信息
                if node_list and node_list[0] in current_node_map:
                    sample_node = current_node_map[node_list[0]]
                    error_detail += t(
                        f"示例节点信息: start_index={sample_node.get('start_index', 'N/A')}, end_index={sample_node.get('end_index', 'N/A')}",
                        f"Sample node info: start_index={sample_node.get('start_index', 'N/A')}, end_index={sample_node.get('end_index', 'N/A')}"
                    )
                log_msg = add_api_log("ERROR", t("未能加载相关页面图片", "Failed to load relevant page images"), error_detail)
                updated_chat = chat_history + [(question, t("未能加载相关页面图片。", "Failed to load relevant page images."))]
                return updated_chat, model_history, log_msg, gr.update(value=question)

            log_msg = add_api_log("API", t("使用VL模式，调用API", "Calling API in VL mode"), t(f"图片数量: {len(retrieved_page_images)}, 模型: {qa_model}", f"Images: {len(retrieved_page_images)}, Model: {qa_model}"))

            answer_prompt = build_vlm_prompt(lang, question, answer_language)

            # 使用异步客户端调用带图片的 VLM
            from openai import AsyncOpenAI
            async_client = AsyncOpenAI(api_key=api_key, base_url=api_base if api_base else None)
            answer = await call_vlm_with_images(
                async_client,
                answer_prompt,
                retrieved_page_images,
                qa_model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                messages_prefix=messages_prefix
            )
            log_msg = add_api_log("API", t("VL模式答案生成完成", "VL answer generated"))

            mode_label = get_text(lang)["mode_vision"]
        else:
            # 文本模式：使用文本作为上下文
            context_parts = []
            for nid in node_list:
                if nid in current_node_map and 'text' in current_node_map[nid]:
                    node_title = current_node_map[nid].get('title', t('未知', 'Unknown'))
                    node_text = current_node_map[nid]['text']
                    context_parts.append(f"## {node_title}\n{node_text}")

            context = "\n\n".join(context_parts)

            # 生成答案
            log_msg = add_api_log("API", t("使用文本模式，调用API生成答案", "Calling API in text mode"), t(f"模型: {qa_model}, Temperature: {temperature}", f"Model: {qa_model}, Temperature: {temperature}"))
            answer_prompt = build_answer_prompt(lang, context, question, answer_language)

            messages = messages_prefix + [{"role": "user", "content": answer_prompt}]
            request_args = {
                "model": qa_model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "presence_penalty": presence_penalty,
                "frequency_penalty": frequency_penalty
            }
            if max_tokens:
                request_args["max_tokens"] = int(max_tokens)

            answer_response = openai_client.chat.completions.create(**request_args)
            answer = answer_response.choices[0].message.content.strip()
            tokens_used = answer_response.usage.total_tokens if hasattr(answer_response, 'usage') else 'N/A'
            log_msg = add_api_log("API", t("文本模式答案生成完成", "Text answer generated"), t(f"Tokens使用: {tokens_used}", f"Tokens used: {tokens_used}"))

            mode_label = get_text(lang)["mode_text"]

        assistant_display = format_chat_reply(
            lang,
            mode_label,
            node_list,
            tree_search_result.get("reasoning", ""),
            answer,
            show_retrieval_details
        )
        updated_chat = chat_history + [(question, assistant_display)]
        updated_model = model_history + [(question, answer)]

        log_msg = add_api_log("SUCCESS", t("问答完成", "Q&A completed"))
        return updated_chat, updated_model, log_msg, gr.update(value="")

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        log_msg = add_api_log("ERROR", t(f"回答失败: {str(e)}", f"Answer failed: {str(e)}"), error_detail)
        return chat_history, model_history, log_msg, gr.update(value=question)

# 构建Gradio界面
with gr.Blocks(title="PageIndex PDF Q&A") as demo:
    text = get_text(DEFAULT_LANG)

    with gr.Row():
        with gr.Column(scale=4):
            header_md = gr.Markdown(render_header(DEFAULT_LANG), elem_id="app-header")
            usage_md = gr.Markdown(render_usage(DEFAULT_LANG))
        with gr.Column(scale=1, min_width=180):
            language_dropdown = gr.Dropdown(
                label=text["language_label"],
                choices=[("中文", "zh"), ("English", "en")],
                value=DEFAULT_LANG
            )

    with gr.Row():
        # 左侧：PDF处理
        with gr.Column(scale=1):
            pdf_section_md = gr.Markdown(f"## {text['pdf_section']}")

            with gr.Tab("上传新PDF / Upload PDF"):
                pdf_input = gr.File(label=text["upload_pdf"], file_types=[".pdf"])
                use_vl_checkbox = gr.Checkbox(label=text["use_vl_mode"], value=False)
                process_btn = gr.Button(text["process_pdf"], variant="primary")
                process_output = gr.Textbox(label=text["process_status"], lines=5, max_lines=20)
                process_status_log = gr.Textbox(
                    label=text["progress_log"],
                    lines=8,
                    max_lines=30,
                    interactive=False,
                    placeholder=text["progress_placeholder"]
                )
                process_result_file = gr.Textbox(label="结果文件路径", visible=False)

            with gr.Tab("加载已处理PDF / Load Processed"):
                processed_dropdown = gr.Dropdown(
                    label=text["processed_pdf"],
                    choices=get_processed_pdfs(),
                    interactive=True
                )
                refresh_btn = gr.Button(text["refresh_list"])
                load_btn = gr.Button(text["load_pdf"], variant="primary")
                load_output = gr.Textbox(label=text["load_status"], lines=3)

        # 右侧：设置和问答
        with gr.Column(scale=2):
            api_section_md = gr.Markdown(f"## {text['api_section']}")

            with gr.Row():
                api_base_input = gr.Textbox(
                    label=text["api_base"],
                    placeholder=text["api_base_placeholder"],
                    value=""
                )
                api_key_input = gr.Textbox(
                    label=text["api_key"],
                    placeholder=text["api_key_placeholder"],
                    type="password"
                )

            with gr.Row():
                model_input = gr.Textbox(
                    label=text["process_model"],
                    value="gpt-4o",
                    placeholder=text["process_model_placeholder"]
                )
                tree_search_model_input = gr.Textbox(
                    label=text["tree_model"],
                    value="gpt-4o-mini",
                    placeholder=text["tree_model_placeholder"]
                )
                qa_model_input = gr.Textbox(
                    label=text["qa_model"],
                    value="gpt-4o",
                    placeholder=text["qa_model_placeholder"]
                )

            model_tips_md = gr.Markdown(render_model_tips(DEFAULT_LANG))

            with gr.Row():
                save_config_btn = gr.Button(text["save_config"], size="sm")
                load_config_btn = gr.Button(text["load_config"], size="sm")
                config_status = gr.Textbox(label=text["config_status"], lines=1, interactive=False)

            qa_section_md = gr.Markdown(f"## {text['qa_section']}")

            question_input = gr.Textbox(
                label=text["question_label"],
                placeholder=text["question_placeholder"],
                lines=2
            )

            temperature_slider = gr.Slider(
                minimum=0,
                maximum=1,
                value=0,
                step=0.1,
                label=text["temperature"]
            )

            ask_btn = gr.Button(text["ask_btn"], variant="primary", size="lg")

            chat_section_md = gr.Markdown(f"## {text['chat_section']}")
            chatbot = gr.Chatbot(elem_id="chatbot", show_label=False, height=420)
            with gr.Row():
                clear_chat_btn = gr.Button(text["clear_chat"], size="sm")

            with gr.Accordion(text["advanced_params"], open=False) as advanced_params:
                system_prompt_input = gr.Textbox(
                    label=text["system_prompt"],
                    placeholder=text["system_prompt_placeholder"],
                    lines=3
                )
                with gr.Row():
                    answer_language_dropdown = gr.Dropdown(
                        label=text["answer_language"],
                        choices=get_answer_language_choices(DEFAULT_LANG),
                        value="auto"
                    )
                    history_turns_slider = gr.Slider(
                        minimum=0,
                        maximum=10,
                        value=3,
                        step=1,
                        label=text["history_turns"]
                    )
                with gr.Row():
                    use_history_in_retrieval_checkbox = gr.Checkbox(label=text["use_history_in_retrieval"], value=True)
                    show_retrieval_checkbox = gr.Checkbox(label=text["show_retrieval_details"], value=False)
                with gr.Row():
                    max_context_nodes_slider = gr.Slider(
                        minimum=1,
                        maximum=20,
                        value=8,
                        step=1,
                        label=text["max_context_nodes"]
                    )
                    max_tokens_slider = gr.Slider(
                        minimum=256,
                        maximum=4096,
                        value=1024,
                        step=64,
                        label=text["max_tokens"]
                    )
                with gr.Row():
                    top_p_slider = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=1,
                        step=0.05,
                        label=text["top_p"]
                    )
                    presence_penalty_slider = gr.Slider(
                        minimum=-2,
                        maximum=2,
                        value=0,
                        step=0.1,
                        label=text["presence_penalty"]
                    )
                    frequency_penalty_slider = gr.Slider(
                        minimum=-2,
                        maximum=2,
                        value=0,
                        step=0.1,
                        label=text["frequency_penalty"]
                    )

            logs_section_md = gr.Markdown(f"## {text['logs_section']}")
            with gr.Row():
                clear_log_btn = gr.Button(text["clear_logs"], size="sm")
            api_log_output = gr.Textbox(
                label=text["log_label"],
                lines=10,
                max_lines=20,
                interactive=False,
                placeholder=text["log_placeholder"]
            )

    model_history_state = gr.State([])

    # 绑定事件
    language_dropdown.change(
        fn=apply_language,
        inputs=[language_dropdown],
        outputs=[
            language_dropdown,
            header_md,
            usage_md,
            pdf_section_md,
            pdf_input,
            use_vl_checkbox,
            process_btn,
            process_output,
            process_status_log,
            processed_dropdown,
            refresh_btn,
            load_btn,
            load_output,
            api_section_md,
            api_base_input,
            api_key_input,
            model_input,
            tree_search_model_input,
            qa_model_input,
            model_tips_md,
            save_config_btn,
            load_config_btn,
            config_status,
            qa_section_md,
            question_input,
            temperature_slider,
            ask_btn,
            chat_section_md,
            clear_chat_btn,
            advanced_params,
            system_prompt_input,
            answer_language_dropdown,
            history_turns_slider,
            use_history_in_retrieval_checkbox,
            max_context_nodes_slider,
            show_retrieval_checkbox,
            max_tokens_slider,
            top_p_slider,
            presence_penalty_slider,
            frequency_penalty_slider,
            logs_section_md,
            clear_log_btn,
            api_log_output
        ]
    )

    process_btn.click(
        fn=process_pdf,
        inputs=[pdf_input, api_base_input, api_key_input, model_input, use_vl_checkbox, language_dropdown],
        outputs=[process_output, process_result_file, processed_dropdown, process_status_log, api_log_output]
    )

    refresh_btn.click(
        fn=lambda: gr.update(choices=get_processed_pdfs()),
        outputs=[processed_dropdown]
    )

    load_btn.click(
        fn=load_processed_pdf,
        inputs=[processed_dropdown, language_dropdown],
        outputs=[load_output]
    )

    ask_btn.click(
        fn=answer_question,
        inputs=[
            question_input,
            chatbot,
            model_history_state,
            api_base_input,
            api_key_input,
            tree_search_model_input,
            qa_model_input,
            temperature_slider,
            top_p_slider,
            max_tokens_slider,
            presence_penalty_slider,
            frequency_penalty_slider,
            system_prompt_input,
            history_turns_slider,
            use_history_in_retrieval_checkbox,
            max_context_nodes_slider,
            show_retrieval_checkbox,
            answer_language_dropdown,
            language_dropdown
        ],
        outputs=[chatbot, model_history_state, api_log_output, question_input]
    )

    question_input.submit(
        fn=answer_question,
        inputs=[
            question_input,
            chatbot,
            model_history_state,
            api_base_input,
            api_key_input,
            tree_search_model_input,
            qa_model_input,
            temperature_slider,
            top_p_slider,
            max_tokens_slider,
            presence_penalty_slider,
            frequency_penalty_slider,
            system_prompt_input,
            history_turns_slider,
            use_history_in_retrieval_checkbox,
            max_context_nodes_slider,
            show_retrieval_checkbox,
            answer_language_dropdown,
            language_dropdown
        ],
        outputs=[chatbot, model_history_state, api_log_output, question_input]
    )

    clear_chat_btn.click(
        fn=clear_chat,
        outputs=[chatbot, model_history_state]
    )

    # 配置保存和加载
    save_config_btn.click(
        fn=save_config,
        inputs=[api_base_input, api_key_input, model_input, tree_search_model_input, qa_model_input, language_dropdown],
        outputs=[config_status]
    )

    load_config_btn.click(
        fn=load_config,
        inputs=[language_dropdown],
        outputs=[api_base_input, api_key_input, model_input, tree_search_model_input, qa_model_input, config_status]
    )

    # 清空日志
    clear_log_btn.click(
        fn=clear_api_logs,
        outputs=[api_log_output]
    )

    # 应用启动时自动加载配置
    demo.load(
        fn=load_config,
        inputs=[language_dropdown],
        outputs=[api_base_input, api_key_input, model_input, tree_search_model_input, qa_model_input, config_status]
    )

if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft(), css=CUSTOM_CSS)
