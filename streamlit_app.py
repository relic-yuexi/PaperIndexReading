import streamlit as st
import os
import json
import time
import asyncio
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import logging
from typing import Dict, List, Optional
import uuid

# 导入PageIndex模块
from pageindex import page_index
from pageindex.utils import ConfigLoader, set_api_config
from openai import OpenAI
from qa_utils import answer_question_async, format_answer_display, build_node_map

# 配置页面
st.set_page_config(
    page_title="PageIndex PDF Q&A System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 目录设置
UPLOAD_DIR = Path("uploaded_pdfs")
RESULTS_DIR = Path("results")
TASKS_DIR = Path("tasks")
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
TASKS_DIR.mkdir(exist_ok=True)

# 任务状态常量
class TaskStatus:
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

# 全局任务存储
tasks_file = TASKS_DIR / "tasks.json"
config_file = TASKS_DIR / "config.json"
sessions_file = TASKS_DIR / "qa_sessions.json"

# 辅助函数定义
def save_tasks():
    """保存任务到文件"""
    try:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            json.dump(st.session_state.tasks, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to save tasks: {e}")

def save_config():
    """保存API配置到文件"""
    try:
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(st.session_state.api_config, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to save config: {e}")

def load_config():
    """从文件加载API配置"""
    try:
        if config_file.exists():
            with open(config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
    return None


def save_sessions():
    """保存问答会话到文件"""
    try:
        with open(sessions_file, 'w', encoding='utf-8') as f:
            json.dump(st.session_state.qa_sessions, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to save sessions: {e}")


def load_sessions():
    """从文件加载问答会话"""
    try:
        if sessions_file.exists():
            with open(sessions_file, encoding='utf-8') as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load sessions: {e}")
    return {}

# 初始化session state
if 'tasks' not in st.session_state:
    # 从文件加载任务
    if tasks_file.exists():
        try:
            with open(tasks_file, 'r', encoding='utf-8') as f:
                st.session_state.tasks = json.load(f)
        except:
            st.session_state.tasks = {}
    else:
        st.session_state.tasks = {}

if 'api_config' not in st.session_state:
    # 尝试从文件加载配置
    saved_config = load_config()
    if saved_config:
        st.session_state.api_config = saved_config
    else:
        st.session_state.api_config = {
            'api_base': '',
            'api_key': '',
            'processing_model': 'qwen2.5:72b',
            'tree_search_model': 'qwen2.5:32b',
            'answer_model': 'qwen2.5:72b'
        }

# 初始化问答会话
if 'qa_sessions' not in st.session_state:
    st.session_state.qa_sessions = load_sessions()

if 'current_session_id' not in st.session_state:
    st.session_state.current_session_id = None

def create_task(pdf_path: str, params: Dict) -> str:
    """创建新的文档处理任务"""
    task_id = str(uuid.uuid4())[:8]
    task = {
        'id': task_id,
        'status': TaskStatus.PENDING,
        'pdf_path': pdf_path,
        'pdf_name': Path(pdf_path).name,
        'params': params,
        'created_at': datetime.now().isoformat(),
        'started_at': None,
        'completed_at': None,
        'logs': [],
        'result': None,
        'error': None
    }
    st.session_state.tasks[task_id] = task
    save_tasks()  # 保存到文件
    return task_id

def update_task_status_in_file(task_id: str, status: str, **kwargs):
    """更新任务状态到文件"""
    try:
        # 从文件加载任务
        if tasks_file.exists():
            with open(tasks_file, 'r', encoding='utf-8') as f:
                tasks_data = json.load(f)
        else:
            tasks_data = {}

        if task_id in tasks_data:
            tasks_data[task_id]['status'] = status
            for key, value in kwargs.items():
                tasks_data[task_id][key] = value

            # 保存到文件
            with open(tasks_file, 'w', encoding='utf-8') as f:
                json.dump(tasks_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to update task status: {e}")

def load_tasks_from_file():
    """从文件加载任务到session_state"""
    try:
        if tasks_file.exists():
            with open(tasks_file, 'r', encoding='utf-8') as f:
                tasks_data = json.load(f)
                st.session_state.tasks = tasks_data
        else:
            st.session_state.tasks = {}
    except Exception as e:
        logger.error(f"Failed to load tasks: {e}")
        st.session_state.tasks = {}

def process_pdf_task(task_id: str):
    """后台PDF处理任务"""
    # 加载任务参数
    try:
        if tasks_file.exists():
            with open(tasks_file, 'r', encoding='utf-8') as f:
                tasks_data = json.load(f)
                task = tasks_data.get(task_id, {})
        else:
            logger.error(f"Task {task_id} not found")
            return
    except Exception as e:
        logger.error(f"Failed to load task {task_id}: {e}")
        return

    # 更新状态为运行中
    update_task_status_in_file(task_id, TaskStatus.RUNNING, started_at=datetime.now().isoformat())

    # 配置API
    try:
        set_api_config(
            api_key=task['params']['api_key'],
            api_base=task['params']['api_base']
        )
    except Exception as e:
        logger.error(f"API config error: {e}")
        update_task_status_in_file(task_id, TaskStatus.FAILED, error=f"API config error: {e}")
        return

    # 自定义日志处理器
    log_messages = []

    class LogHandler(logging.Handler):
        def __init__(self, task_id_param):
            super().__init__()
            self.task_id = task_id_param
            self.log_file = TASKS_DIR / f"{task_id_param}_logs.json"

        def emit(self, record):
            log_msg = self.format(record)
            log_messages.append(log_msg)

            # 保存日志到文件
            try:
                with open(self.log_file, 'w', encoding='utf-8') as f:
                    json.dump(log_messages, f, indent=2, ensure_ascii=False)
            except:
                pass

    # 设置日志处理器
    log_handler = LogHandler(task_id)
    log_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    log_handler.setFormatter(formatter)
    logger.addHandler(log_handler)

    try:
        # 处理PDF
        result = page_index(
            doc=task['pdf_path'],
            model=task['params']['processing_model'],
            toc_check_page_num=task['params']['toc_check_page_num'],
            max_page_num_each_node=task['params']['max_pages_per_node'],
            max_token_num_each_node=task['params']['max_tokens_per_node'],
            if_add_node_id=task['params']['if_add_node_id'],
            if_add_node_summary=task['params']['if_add_node_summary'],
            if_add_doc_description=task['params']['if_add_doc_description'],
            if_add_node_text=task['params']['if_add_node_text'],
            show_progress='yes',
            api_key=task['params']['api_key'],
            api_base=task['params']['api_base']
        )

        # 保存结果
        pdf_name = Path(task['pdf_path']).stem
        output_file = RESULTS_DIR / f"{pdf_name}_{task_id}_structure.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        update_task_status_in_file(
            task_id,
            TaskStatus.COMPLETED,
            completed_at=datetime.now().isoformat(),
            result=result,
            output_file=str(output_file)
        )

        logger.info(f"Task {task_id} completed successfully")

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        log_messages.append(error_msg)

        # 保存错误日志
        log_file = TASKS_DIR / f"{task_id}_logs.json"
        try:
            with open(log_file, 'w', encoding='utf-8') as f:
                json.dump(log_messages, f, indent=2, ensure_ascii=False)
        except:
            pass

        update_task_status_in_file(
            task_id,
            TaskStatus.FAILED,
            completed_at=datetime.now().isoformat(),
            error=error_msg
        )

        logger.error(f"Task {task_id} failed: {error_msg}")
    finally:
        logger.removeHandler(log_handler)

def render_sidebar():
    """渲染侧边栏导航"""
    st.sidebar.title("📚 PageIndex")
    st.sidebar.markdown("---")

    # 页面选择
    page = st.sidebar.radio(
        "导航",
        ["文档处理", "智能问答", "任务管理", "系统设置"]
    )

    st.sidebar.markdown("---")

    # 任务统计
    total_tasks = len(st.session_state.tasks)
    running_tasks = sum(1 for t in st.session_state.tasks.values() if t['status'] == TaskStatus.RUNNING)
    completed_tasks = sum(1 for t in st.session_state.tasks.values() if t['status'] == TaskStatus.COMPLETED)

    st.sidebar.markdown("### 📊 任务统计")
    st.sidebar.metric("总计", total_tasks)
    st.sidebar.metric("运行中", running_tasks)
    st.sidebar.metric("已完成", completed_tasks)

    return page

def render_document_processing_page():
    """文档处理页面"""
    st.title("📄 文档处理")

    st.markdown("""
    上传PDF文档并配置处理参数。处理将在后台进行，您可以随时查看进度。
    """)

    # 参数配置区域
    with st.expander("⚙️ 高级参数配置", expanded=True):
        col1, col2 = st.columns(2)

        with col1:
            toc_check_pages = st.number_input(
                "TOC检测页数",
                min_value=0,
                max_value=100,
                value=0,  # 默认0，跳过TOC检测
                step=1,
                help="设置为0跳过TOC检测，推荐用于学术论文"
            )

            max_pages_per_node = st.number_input(
                "每节点最大页数",
                min_value=5,
                max_value=50,
                value=10,
                step=1,
                help="每个树节点包含的最大页数"
            )

            max_tokens_per_node = st.number_input(
                "每节点最大标记数",
                min_value=5000,
                max_value=50000,
                value=20000,
                step=5000,
                help="每个树节点包含的最大标记数"
            )

        with col2:
            if_add_node_id = st.selectbox(
                "添加节点ID",
                ["yes", "no"],
                index=0,
                help="是否为每个节点添加唯一标识符"
            )

            if_add_node_summary = st.selectbox(
                "生成节点摘要",
                ["yes", "no"],
                index=0,
                help="是否为每个节点生成AI摘要"
            )

            if_add_doc_description = st.selectbox(
                "生成文档描述",
                ["yes", "no"],
                index=1,
                help="是否生成文档整体描述"
            )

            if_add_node_text = st.selectbox(
                "添加节点文本内容",
                ["yes", "no"],
                index=0,
                help="是否为每个节点添加完整的文本内容（推荐：yes）"
            )

    st.markdown("---")

    # 文件上传
    st.subheader("📤 上传PDF文档")
    uploaded_file = st.file_uploader(
        "选择PDF文件",
        type=['pdf'],
        help="支持所有标准PDF格式"
    )

    if uploaded_file is not None:
        # 保存上传的文件
        pdf_path = UPLOAD_DIR / uploaded_file.name
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success(f"✅ 文件已上传: {uploaded_file.name}")

        # 显示文件信息
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("文件名", uploaded_file.name)
        with col2:
            file_size_mb = uploaded_file.size / (1024 * 1024)
            st.metric("文件大小", f"{file_size_mb:.2f} MB")
        with col3:
            st.metric("TOC检测", "跳过" if toc_check_pages == 0 else f"前{toc_check_pages}页")

        st.markdown("---")

        # 处理按钮
        if st.button("🚀 开始处理", type="primary", use_container_width=True):
            # 创建任务
            params = {
                'processing_model': st.session_state.api_config['processing_model'],
                'toc_check_page_num': toc_check_pages,
                'max_pages_per_node': max_pages_per_node,
                'max_tokens_per_node': max_tokens_per_node,
                'if_add_node_id': if_add_node_id,
                'if_add_node_summary': if_add_node_summary,
                'if_add_doc_description': if_add_doc_description,
                'if_add_node_text': if_add_node_text,
                'api_key': st.session_state.api_config['api_key'],
                'api_base': st.session_state.api_config['api_base']
            }

            task_id = create_task(str(pdf_path), params)

            # 在后台线程中运行任务
            import threading
            thread = threading.Thread(
                target=process_pdf_task,
                args=(task_id,),
                daemon=True
            )
            thread.start()

            st.success(f"✅ 任务已创建！ID: {task_id}")
            st.info("💡 任务已在后台运行，请切换到'任务管理'页面查看进度")

def render_qa_page():
    """智能问答页面 - CherryStudio风格界面 (美化版)"""

    # --- 1. Global Styles for QA Page ---
    st.markdown("""
    <style>
    /* 隐藏默认导航 */
    div[data-testid="stSidebarNav"] {display: none;}

    /* 浅色主题背景 - 全局 */
    .stApp {
        background-color: #f5f7fa;
        color: #1f2937;
    }

    /* --- 侧边栏区域 (左列) --- */
    div[data-testid="column"]:nth-of-type(1) {
        background-color: #ffffff;
        padding: 1rem;
        border-right: 1px solid #e5e7eb;
        min-height: 80vh;
        overflow-y: auto;
    }

    /* 侧边栏按钮 - 通用样式 (话题项) */
    div[data-testid="column"]:nth-of-type(1) .stButton button[kind="secondary"] {
        background-color: transparent;
        color: #6b7280;
        border: 1px solid transparent;
        text-align: left;
        padding: 0.8rem 1rem;
        transition: all 0.2s ease;
        border-radius: 8px;
        width: 100%;
        display: flex;
        justify-content: flex-start;
    }

    div[data-testid="column"]:nth-of-type(1) .stButton button[kind="secondary"]:hover {
        background-color: #f3f4f6;
        color: #1f2937;
        border-color: #e5e7eb;
    }

    /* 侧边栏按钮 - 选中状态 (Primary) */
    div[data-testid="column"]:nth-of-type(1) .stButton button[kind="primary"] {
        background: linear-gradient(90deg, #eff6ff 0%, #dbeafe 100%);
        color: #1e40af;
        border: 1px solid #93c5fd;
        border-left: 4px solid #3b82f6;
        text-align: left;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        width: 100%;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.1);
        font-weight: 500;
    }

    /* "新建话题" 按钮特殊样式 */
    div[data-testid="column"]:nth-of-type(1) div.stButton:first-child button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        font-weight: 600;
        margin-bottom: 20px;
        text-align: center;
        justify-content: center;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }
    div[data-testid="column"]:nth-of-type(1) div.stButton:first-child button:hover {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        box-shadow: 0 6px 16px rgba(59, 130, 246, 0.4);
    }

    /* --- 聊天区域 (右列) --- */

    /* 头部样式 */
    .chat-header {
        padding: 1.5rem 0;
        border-bottom: 2px solid #e5e7eb;
        margin-bottom: 1.5rem;
        background: white;
    }
    .chat-header h3 {
        margin: 0;
        font-size: 1.4rem;
        font-weight: 600;
        color: #111827;
    }
    .chat-doc-tag {
        display: inline-flex;
        align-items: center;
        background: #eff6ff;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
        color: #1e40af;
        margin-top: 8px;
        border: 1px solid #bfdbfe;
    }

    /* 消息气泡容器 */
    .stChatMessage {
        background-color: transparent;
        gap: 1rem;
        padding: 1rem 0;
    }

    /* 头像样式 */
    .stChatMessage .stChatMessageAvatar {
        background-color: #f3f4f6;
        border: 1px solid #e5e7eb;
    }

    /* 消息内容框 */
    div[data-testid="stChatMessageContent"] {
        border-radius: 12px;
        padding: 1rem 1.25rem;
        font-size: 0.95rem;
        line-height: 1.6;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }

    /* AI 回复样式 */
    div[data-testid="stChatMessage"][aria-label="assistant"]
        div[data-testid="stChatMessageContent"] {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        color: #1f2937;
    }

    /* 用户消息样式 */
    div[data-testid="stChatMessage"][aria-label="user"] {
        flex-direction: row-reverse;
    }
    div[data-testid="stChatMessage"][aria-label="user"]
        div[data-testid="stChatMessageContent"] {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
    }

    /* 输入框样式优化 */
    .stChatInput {
        padding-bottom: 1rem;
        background: white;
        position: sticky;
        bottom: 0;
        z-index: 100;
    }
    .stChatInput textarea {
        background-color: #ffffff;
        color: #1f2937;
        border: 2px solid #e5e7eb;
        border-radius: 12px;
    }
    .stChatInput textarea:focus {
        border-color: #3b82f6;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
    }

    /* 滚动条美化 */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #f3f4f6;
    }
    ::-webkit-scrollbar-thumb {
        background: #d1d5db;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #9ca3af;
    }

    /* 调整Expander样式 */
    .streamlit-expanderHeader {
        background-color: #ffffff;
        border-radius: 8px;
        border: 1px solid #e5e7eb;
        color: #4b5563;
    }

    /* 欢迎页面样式 */
    .welcome-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 50vh;
        color: #6b7280;
        text-align: center;
    }
    .welcome-icon {
        font-size: 4rem;
        opacity: 0.3;
        margin-bottom: 1rem;
    }
    .welcome-title {
        color: #111827;
        margin: 20px 0 10px 0;
        font-size: 1.8rem;
        font-weight: 600;
    }
    .welcome-subtitle {
        color: #6b7280;
        font-size: 1rem;
    }

    /* 删除会话按钮 */
    .delete-session-btn {
        opacity: 0;
        transition: opacity 0.2s;
    }
    .session-item:hover .delete-session-btn {
        opacity: 1;
    }
    </style>
    """, unsafe_allow_html=True)

    # --- 2. Data Preparation ---
    completed_tasks = [
        (task_id, task) for task_id, task in st.session_state.tasks.items()
        if task['status'] == TaskStatus.COMPLETED
    ]

    # --- 3. Layout ---
    col_sidebar, col_main = st.columns([1.2, 4], gap="large")

    # === LEFT COLUMN: Topics ===
    with col_sidebar:
        # New Topic Button (Prominent)
        if st.button("✨ 新建话题", use_container_width=True, type="primary"):
            st.session_state.current_session_id = None
            st.rerun()

        st.markdown(
            "<div style='height: 10px'></div>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<div style='color: #666; font-size: 0.8rem; "
            "padding-left: 5px; margin-bottom: 10px; "
            "text-transform: uppercase; letter-spacing: 1px;'>历史记录</div>",
            unsafe_allow_html=True
        )

        # Topics List
        if not st.session_state.qa_sessions:
            st.markdown("""
            <div style='text-align: center; color: #555;
                        padding: 20px; font-size: 0.9rem;'>
                暂无历史记录<br>点击上方按钮开始
            </div>
            """, unsafe_allow_html=True)
        else:
            # Sort by time
            sorted_sessions = sorted(
                st.session_state.qa_sessions.items(),
                key=lambda x: x[1]['created_at'],
                reverse=True
            )

            for s_id, s_data in sorted_sessions:
                # Title formatting
                title = s_data['title']
                if len(title) > 18:
                    title = title[:18] + "..."

                # Active state check
                is_active = (s_id == st.session_state.current_session_id)
                button_type = "primary" if is_active else "secondary"

                # Adding an icon to the title
                icon = '📂' if is_active else '💬'
                display_title = f"{icon} {title}"

                col_btn, col_del = st.columns([5, 1])
                with col_btn:
                    if st.button(
                        display_title,
                        key=f"s_{s_id}",
                        help=f"{s_data['title']}\n文档: {s_data['doc_name']}",
                        type=button_type,
                        use_container_width=True
                    ):
                        st.session_state.current_session_id = s_id
                        st.rerun()
                with col_del:
                    if st.button("🗑️", key=f"del_{s_id}", help="删除此会话"):
                        del st.session_state.qa_sessions[s_id]
                        save_sessions()  # 保存到文件
                        if st.session_state.current_session_id == s_id:
                            st.session_state.current_session_id = None
                        st.rerun()

    # === RIGHT COLUMN: Chat ===
    with col_main:
        # Settings (Collapsible)
        with st.expander("⚙️ 模型参数与系统设定", expanded=False):
            c_set1, c_set2 = st.columns(2)
            with c_set1:
                temperature = st.slider(
                    "随机性 (Temperature)",
                    0.0, 2.0, 0.0, 0.1,
                    help="值越大回答越随机"
                )
                history_turns = st.number_input(
                    "附带历史轮数", 0, 10, 2
                )
            with c_set2:
                max_tokens = st.number_input(
                    "最大Token数", 100, 32000, 4000
                )
                show_details = st.checkbox("显示检索详情", value=True)
            system_prompt = st.text_area(
                "系统提示词 (System Prompt)",
                "",
                height=68,
                placeholder="你可以设定AI的角色，例如：'你是一个严谨的学术助手'..."
            )

        # Check if we have an active session
        current_id = st.session_state.current_session_id
        has_active_session = (
            current_id and current_id in st.session_state.qa_sessions
        )

        if has_active_session:
            # === Active Chat Session ===
            session = st.session_state.qa_sessions[current_id]

            # Chat Header
            st.markdown(f"""
            <div class="chat-header">
                <h3>{session['title']}</h3>
                <div class="chat-doc-tag">📄 {session['doc_name']}</div>
            </div>
            """, unsafe_allow_html=True)

            # Display Chat History
            chat_container = st.container()
            with chat_container:
                for user_msg, assistant_msg in session['history']:
                    with st.chat_message("user", avatar="🧑‍💻"):
                        st.write(user_msg)
                    with st.chat_message("assistant", avatar="🤖"):
                        st.markdown(assistant_msg, unsafe_allow_html=True)

            # Chat Input
            prompt = st.chat_input(
                "输入你的问题...",
                key=f"chat_input_{current_id}"
            )

            if prompt:
                # Display user message immediately
                with chat_container:
                    with st.chat_message("user", avatar="🧑‍💻"):
                        st.write(prompt)

                # Check Prerequisites
                if not st.session_state.api_config['api_key']:
                    st.error("❌ 未配置 API Key，请前往[系统设置]页面配置。")
                    st.stop()

                task_id = session['doc_id']
                if task_id not in st.session_state.tasks:
                    st.error("⚠️ 关联的任务或文档已被删除。")
                    st.stop()

                task = st.session_state.tasks[task_id]
                result_file = task.get('output_file')
                if not result_file or not os.path.exists(result_file):
                    st.error("⚠️ 找不到文档分析结果文件。")
                    st.stop()

                # Generate Answer
                with chat_container:
                    with st.chat_message("assistant", avatar="🤖"):
                        with st.spinner("🤔 思考中..."):
                            try:
                                # Load doc data
                                with open(result_file, 'r', encoding='utf-8') as f:
                                    doc_data = json.load(f)

                                # Call Async QA
                                result = asyncio.run(answer_question_async(
                                    question=prompt,
                                    doc_data=doc_data,
                                    tree_search_model=st.session_state.api_config[
                                        'tree_search_model'
                                    ],
                                    qa_model=st.session_state.api_config[
                                        'answer_model'
                                    ],
                                    api_key=st.session_state.api_config['api_key'],
                                    api_base=st.session_state.api_config['api_base'],
                                    temperature=temperature,
                                    max_tokens=max_tokens,
                                    system_prompt=system_prompt,
                                    history=session['history'],
                                    history_turns=history_turns
                                ))

                                formatted_ans = format_answer_display(
                                    result, show_details
                                )
                                st.markdown(formatted_ans, unsafe_allow_html=True)

                                # Update History
                                session['history'].append((prompt, formatted_ans))
                                save_sessions()  # 保存到文件

                                # Update Title if first question
                                if len(session['history']) == 1:
                                    clean_prompt = prompt.strip()
                                    new_title = clean_prompt[:20]
                                    if len(clean_prompt) > 20:
                                        new_title += "..."
                                    session['title'] = new_title
                                    st.rerun()

                            except Exception as e:
                                st.error(f"生成回答时出错: {str(e)}")
                                logger.error(f"QA Error: {e}")

        else:
            # === Empty State -> Create Session ===
            st.markdown("""
            <div class="chat-header">
                <h3>👋 欢迎使用 PageIndex</h3>
                <div style="color:#666; font-size: 0.9rem; margin-top:5px;">
                    基于知识库的智能问答助手
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Welcome Content
            st.markdown("""
            <div class="welcome-container">
                <div class="welcome-icon">📚</div>
                <h2 class="welcome-title">开启新的探索</h2>
                <p class="welcome-subtitle">选择一个已处理的 PDF 文档进行深入对话</p>
            </div>
            """, unsafe_allow_html=True)

            # Selection Area
            c1, c2, c3 = st.columns([1, 2, 1])
            with c2:
                if not completed_tasks:
                    st.warning(
                        "暂无已完成的文档任务。"
                        "请先前往 **文档处理** 页面上传文件。"
                    )
                else:
                    doc_options = {
                        f"{t['pdf_name']}": t_id
                        for t_id, t in completed_tasks
                    }
                    selected_doc_name = st.selectbox(
                        "选择文档",
                        list(doc_options.keys()),
                        label_visibility="collapsed"
                    )

                    if st.button(
                        "🚀 开始对话",
                        use_container_width=True,
                        type="primary"
                    ):
                        # Create session
                        new_id = str(uuid.uuid4())[:8]
                        doc_id = doc_options[selected_doc_name]
                        st.session_state.qa_sessions[new_id] = {
                            'doc_id': doc_id,
                            'doc_name': selected_doc_name,
                            'history': [],
                            'title': f"{selected_doc_name[:15]} 对话",
                            'created_at': datetime.now().isoformat()
                        }
                        save_sessions()  # 保存到文件
                        st.session_state.current_session_id = new_id
                        st.rerun()

def render_task_management_page():
    """任务管理页面"""
    st.title("📋 任务管理")

    st.markdown("""
    查看和管理所有文档处理任务。
    """)

    # 加载最新任务
    load_tasks_from_file()

    # 任务列表
    if not st.session_state.tasks:
        st.info("📭 暂无任务，请先在'文档处理'页面创建任务")
        return

    # 筛选器
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        filter_status = st.selectbox(
            "筛选状态",
            ["all", TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.COMPLETED, TaskStatus.FAILED],
            format_func=lambda x: "全部" if x == "all" else {
                TaskStatus.PENDING: "等待中",
                TaskStatus.RUNNING: "运行中",
                TaskStatus.COMPLETED: "已完成",
                TaskStatus.FAILED: "失败"
            }[x],
            key="filter_status"
        )

    with col2:
        if st.button("🔄 刷新"):
            load_tasks_from_file()
            st.rerun()

    with col3:
        if st.button("🗑️ 清空已完成"):
            # 从文件加载当前任务
            if tasks_file.exists():
                with open(tasks_file, 'r', encoding='utf-8') as f:
                    tasks_data = json.load(f)
                # 过滤掉已完成的任务
                tasks_data = {
                    k: v for k, v in tasks_data.items()
                    if v['status'] != TaskStatus.COMPLETED
                }
                # 保存回文件
                with open(tasks_file, 'w', encoding='utf-8') as f:
                    json.dump(tasks_data, f, indent=2, ensure_ascii=False)
                # 更新session_state
                st.session_state.tasks = tasks_data
                st.success("✅ 已清空已完成任务")
                st.rerun()

    # 自动刷新选项
    col1, col2 = st.columns([3, 1])
    with col2:
        auto_refresh = st.checkbox("自动刷新", value=False, help="每3秒自动刷新页面查看进度")

    if auto_refresh:
        time.sleep(3)
        st.rerun()

    # 显示任务
    filtered_tasks = (
        st.session_state.tasks.values()
        if filter_status == "all"
        else [t for t in st.session_state.tasks.values() if t['status'] == filter_status]
    )

    for task in sorted(filtered_tasks, key=lambda x: x['created_at'], reverse=True):
        with st.container():
            # 状态指示器
            status_colors = {
                TaskStatus.PENDING: "🟡",
                TaskStatus.RUNNING: "🔵",
                TaskStatus.COMPLETED: "🟢",
                TaskStatus.FAILED: "🔴"
            }
            status_text = {
                TaskStatus.PENDING: "等待中",
                TaskStatus.RUNNING: "运行中",
                TaskStatus.COMPLETED: "已完成",
                TaskStatus.FAILED: "失败"
            }

            # 任务信息头部
            col1, col2, col3, col4 = st.columns([4, 2, 2, 2])
            with col1:
                st.markdown(f"{status_colors[task['status']]} **{task['pdf_name']}**")
                st.caption(f"任务ID: {task['id']}")
            with col2:
                st.metric("状态", status_text[task['status']])
            with col3:
                if task['started_at']:
                    duration = datetime.fromisoformat(task['completed_at'] or datetime.now().isoformat()) - \
                             datetime.fromisoformat(task['started_at'])
                    st.metric("运行时长", f"{duration.total_seconds():.0f}s")
            with col4:
                if st.button("👁️ 查看详情", key=f"view_{task['id']}"):
                    st.session_state[f'show_task_{task["id"]}'] = True

            # 任务详情
            if st.session_state.get(f'show_task_{task["id"]}', False):
                with st.expander("📄 任务详情", expanded=False):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**参数配置**:")
                        st.json(task['params'])
                    with col2:
                        st.write("**时间信息**:")
                        st.json({
                            'created_at': task['created_at'],
                            'started_at': task['started_at'],
                            'completed_at': task['completed_at']
                        })

                    # 实时日志
                    log_file = TASKS_DIR / f"{task['id']}_logs.json"
                    if log_file.exists():
                        try:
                            with open(log_file, 'r', encoding='utf-8') as f:
                                log_messages = json.load(f)
                            if log_messages:
                                st.write("**处理日志**:")
                                log_text = "\n".join(log_messages[-50:])  # 显示最近50条日志
                                st.text_area("日志", log_text, height=300, disabled=True)
                        except Exception as e:
                            st.warning(f"无法加载日志: {e}")
                    elif 'logs' in task and task['logs']:
                        # 兼容旧版本格式
                        st.write("**处理日志**:")
                        log_text = "\n".join(task['logs'][-50:])
                        st.text_area("日志", log_text, height=300, disabled=True)

                    # 错误信息
                    if task['error']:
                        st.error(f"**错误信息**: {task['error']}")

                    # 结果文件
                    if task.get('output_file') and os.path.exists(task['output_file']):
                        st.success(f"✅ 结果已保存到: {task['output_file']}")

                if st.button("❌ 关闭", key=f"close_{task['id']}"):
                    st.session_state[f'show_task_{task["id"]}'] = False
                    st.rerun()

            st.markdown("---")

def render_settings_page():
    """系统设置页面"""
    st.title("⚙️ 系统设置")

    st.markdown("""
    配置API密钥和默认参数。
    """)

    # API配置
    st.subheader("🔑 API配置")
    with st.form("api_config_form"):
        api_base = st.text_input(
            "API Base URL",
            value=st.session_state.api_config['api_base'],
            placeholder="https://api.openai.com/v1 或 https://uni-api.cstcloud.cn/v1",
            help="留空使用默认OpenAI API"
        )

        api_key = st.text_input(
            "API Key",
            type="password",
            value=st.session_state.api_config['api_key'],
            placeholder="输入你的API密钥",
            help="你的OpenAI或兼容提供商的API密钥"
        )

        st.markdown("---")

        st.subheader("🤖 默认模型配置")
        col1, col2 = st.columns(2)

        with col1:
            processing_model = st.text_input(
                "文档处理模型",
                value=st.session_state.api_config['processing_model'],
                placeholder="如: qwen2.5:72b, gpt-4o",
                help="用于PDF结构分析和生成摘要"
            )

            tree_search_model = st.text_input(
                "树搜索模型",
                value=st.session_state.api_config['tree_search_model'],
                placeholder="如: qwen2.5:32b, gpt-4o-mini",
                help="用于在树结构中搜索相关节点"
            )

        with col2:
            answer_model = st.text_input(
                "答案生成模型",
                value=st.session_state.api_config['answer_model'],
                placeholder="如: qwen2.5:72b, gpt-4o",
                help="用于生成最终答案"
            )

        submitted = st.form_submit_button("💾 保存配置", type="primary")

        if submitted:
            st.session_state.api_config.update({
                'api_base': api_base,
                'api_key': api_key,
                'processing_model': processing_model,
                'tree_search_model': tree_search_model,
                'answer_model': answer_model
            })
            save_config()  # 持久化配置到文件
            st.success("✅ 配置已保存（下次启动自动加载）")

    st.markdown("---")

    # 使用说明
    st.subheader("💡 模型推荐")
    st.markdown("""
    ### 📖 文档处理模型
    - **推荐**: `qwen2.5:72b`, `qwen2.5:32b`, `qwen2.5:14b`
    - **避免**: `qwen2.5-vl` 系列（专为图像设计，处理PDF较慢）

    ### 🔍 树搜索模型
    - **推荐**: `qwen2.5:32b`, `gpt-4o-mini`
    - **特点**: 速度快，成本低

    ### 💬 答案生成模型
    - **推荐**: `qwen2.5:72b`, `gpt-4o`
    - **特点**: 质量高，理解能力强

    ### ⚠️ 重要提示
    - **学术论文**: 建议将TOC检测设置为0跳过
    - **快速处理**: 使用更小的模型如 `qwen2.5:14b`
    - **高质量**: 使用更大的模型如 `qwen2.5:72b`
    """)

    st.markdown("---")

    # 清空数据
    st.subheader("🗑️ 数据管理")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("清空所有任务", type="secondary"):
            st.session_state.tasks = {}
            st.success("✅ 任务已清空")

    with col2:
        if st.button("重置配置", type="secondary"):
            st.session_state.api_config = {
                'api_base': '',
                'api_key': '',
                'processing_model': 'qwen2.5:72b',
                'tree_search_model': 'qwen2.5:32b',
                'answer_model': 'qwen2.5:72b'
            }
            st.success("✅ 配置已重置")

    with col3:
        if st.button("查看存储位置", type="secondary"):
            st.info(f"""
            **存储目录**:
            - 上传文件: {UPLOAD_DIR.absolute()}
            - 处理结果: {RESULTS_DIR.absolute()}
            - 任务记录: {TASKS_DIR.absolute()}
            """)

def main():
    """主函数"""
    # 渲染侧边栏
    page = render_sidebar()

    # 渲染主内容
    if page == "文档处理":
        render_document_processing_page()
    elif page == "智能问答":
        render_qa_page()
    elif page == "任务管理":
        render_task_management_page()
    elif page == "系统设置":
        render_settings_page()

    # 页脚
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "Built with ❤️ using PageIndex Technology"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
