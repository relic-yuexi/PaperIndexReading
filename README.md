# 📚 PageIndex PDF Q&A System

A beautiful and user-friendly Gradio interface for intelligent PDF document analysis and question-answering, built on the innovative **PageIndex** technology.

![PageIndex Logo](https://img.shields.io/badge/PageIndex-Technology-blue?style=for-the-badge)
![Gradio](https://img.shields.io/badge/Gradio-Interface-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

## 🎯 What is PageIndex?

**PageIndex** is a revolutionary "vectorless, reasoning-based RAG system" that transforms how large language models interact with long documents. Unlike traditional vector-based approaches that rely on chunking and similarity search, PageIndex uses a sophisticated tree-based structure to organize documents and leverages LLM reasoning for intelligent retrieval.

### ✨ Key Advantages

- **🧠 Reasoning-Based Retrieval**: Instead of simple similarity matching, it simulates how human experts navigate complex documents through tree search and reasoning
- **📄 No Chunking Required**: Documents are organized into natural hierarchical sections, preserving document structure and context
- **🎯 High Accuracy**: Achieves state-of-the-art **98.7% accuracy** on the FinanceBench benchmark
- **📍 Better Explainability**: Every answer includes page references and section information for full traceability
- **⚡ Efficient**: No vector database required - just structured data and intelligent reasoning

## 🚀 Features

### Core Capabilities

- **📖 PDF Structure Analysis**: Automatically extracts and builds hierarchical tree indexes from PDF documents
- **💬 Intelligent Q&A**: Ask questions in natural language and receive detailed, contextual answers
- **🔍 Tree-Based Search**: Uses LLM reasoning to navigate document structure and find relevant sections
- **📸 Vision Mode**: Optional visual mode that leverages page images for enhanced understanding
- **💾 Persistent Storage**: Processed documents are cached for quick re-access
- **⚙️ Configurable Models**: Support for different LLM models for various tasks

### Interface Highlights

- **🎨 Clean UI**: Beautiful Gradio interface with real-time progress tracking
- **📊 Detailed Logs**: Comprehensive API call logs for transparency
- **💡 Smart Suggestions**: Built-in recommendations for optimal model selection
- **🔐 Secure**: Local processing with optional cloud API integration

## 📋 Requirements

- **Python**: 3.12 or higher
- **Package Manager**: [uv](https://github.com/astral-sh/uv) (recommended) or pip
- **API Access**: OpenAI-compatible API key (or other compatible providers)
- **Dependencies**: See `pyproject.toml` for details

## 🛠️ Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd PaperIndexReading
```

### 2. Install Dependencies

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

### 3. Choose Your Interface

This project supports two interfaces:

#### Option A: Streamlit Interface (Recommended) ✨

**Better for production use with:**
- ✅ Background task processing
- ✅ Task queue and monitoring
- ✅ Separate processing and Q&A workflows
- ✅ Better parameter configuration
- ✅ Real-time progress tracking

**Start Streamlit:**
```bash
# Method 1: Using the launcher script
python run_streamlit.py

# Method 2: Direct streamlit command
streamlit run streamlit_app.py

# Method 3: Using python -m
python -m streamlit run streamlit_app.py
```

The Streamlit app will start on `http://localhost:8501`

#### Option B: Gradio Interface (Legacy)

```bash
python gradio_app.py
```

The Gradio app will start on `http://localhost:7860`

---

**Recommendation**: Use **Streamlit** for better task management and production deployment. Gradio is kept for backward compatibility.

## 📖 How to Use

### Using Streamlit Interface (Recommended)

#### Step 1: Configure API Settings

1. Start the Streamlit application
2. Go to **System Settings** in the sidebar
3. Enter your API configuration:
   - **API Base URL** (optional, defaults to OpenAI)
   - **API Key** (required)
   - **Default Models** (can be customized)
4. Click **Save Configuration** 💾

#### Step 2: Process Documents

1. Navigate to **Document Processing** page
2. Configure advanced parameters:
   - **TOC Check Pages**: Set to 0 for academic papers (skips TOC detection)
   - **Max Pages per Node**: Control tree granularity
   - **Max Tokens per Node**: Control node size
   - Enable/disable **Node IDs**, **Summaries**, etc.
3. Upload your PDF file
4. Click **Start Processing** 🚀
5. Processing runs in **background** - you can navigate away

#### Step 3: Monitor Progress

1. Go to **Task Management** page
2. View all tasks with real-time status:
   - 🟡 Pending
   - 🔵 Running
   - 🟢 Completed
   - 🔴 Failed
3. Click **View Details** to see:
   - Live processing logs
   - Configuration parameters
   - Runtime statistics
   - Output files

#### Step 4: Ask Questions

1. Navigate to **Q&A** page
2. Select a processed document from the dropdown
3. Enter your question in natural language
4. Adjust **Temperature** (0 = precise, 1 = creative)
5. Get detailed answers with page references

---

### Using Gradio Interface (Legacy)

#### Step 1: Configure API Settings

1. Open the Gradio app in your browser
2. Navigate to the **API Settings** section
3. Enter your API configuration
4. Click **Save Configuration** 💾

#### Step 2: Process a PDF

1. Go to the **Upload New PDF** tab
2. Upload your PDF file
3. Click **Process PDF** (blocking operation)

#### Step 3: Ask Questions

1. Navigate to the **Q&A Section**
2. Enter your question
3. Get answers with page references

---

### 📋 Quick Start Guide

**For Academic Papers:**
```bash
# Start Streamlit
streamlit run streamlit_app.py

# In the app:
# 1. System Settings → Configure API
# 2. Document Processing:
#    - TOC Check Pages: 0 (skip TOC)
#    - Processing Model: qwen2.5:32b
#    - Upload PDF
# 3. Task Management → Monitor progress
# 4. Q&A → Ask questions
```

**For Reports with TOC:**
```bash
# Keep TOC detection enabled
# In Document Processing:
# - TOC Check Pages: 20 (check first 20 pages)
# - Enable summaries for better navigation
```

## 🎮 Example Workflow

```
1. Upload: annual_report_2023.pdf
   ↓
2. Processing: Extract document structure (1-5 minutes for complex docs)
   ↓
3. Ask: "What were the company's main revenue drivers?"
   ↓
4. Answer: Detailed response with page references and reasoning
```

## 💡 Model Recommendations

### For PDF Processing
- **Best Quality**: `gpt-4o`, `qwen2.5:72b`
- **Fast & Cost-Effective**: `qwen2.5:32b`, `qwen2.5:14b`

### For Tree Search
- **Recommended**: `gpt-4o-mini`, `qwen2.5:32b`
- **Budget Option**: `qwen2.5:14b`

### For Answer Generation
- **High Quality**: `gpt-4o`, `qwen2.5-vl:72b` (for VL mode)
- **Balanced**: `gpt-4o-mini`, `qwen2.5:72b`

⚠️ **Important Tips**:
- ❌ Avoid using VL models (like `qwen2.5-vl`) for PDF processing - they're designed for images
- ✅ Use pure text models for processing PDFs
- 📝 Complex documents may take 1-5 minutes to process

## 🏗️ Project Structure

```
PaperIndexReading/
├── 📄 streamlit_app.py      # ✨ Main Streamlit interface (Recommended)
├── 📄 run_streamlit.py      # Streamlit launcher script
├── 📄 gradio_app.py          # Gradio interface (Legacy)
├── 📄 run_pageindex.py      # Command-line PageIndex runner
├── 📁 pageindex/            # Core PageIndex library
│   ├── 📄 __init__.py
│   ├── 📄 page_index.py     # Main PageIndex logic
│   ├── 📄 utils.py          # Utility functions
│   ├── 📄 config.yaml       # Default configuration
│   └── 📄 page_index_md.py  # Markdown processing
├── 📁 uploaded_pdfs/        # Uploaded PDF files
├── 📁 results/              # Processed document structures
├── 📁 tasks/                # Task management records
├── 📁 pdf_images/           # Extracted page images (VL mode)
├── 📄 README.md             # This file
└── 📄 README_zh.md          # 中文说明文件
```

## 🔧 Configuration Options

### API Settings

| Parameter | Description | Example |
|-----------|-------------|---------|
| API Base URL | Custom API endpoint | `https://api.openai.com/v1` |
| API Key | Authentication key | `sk-...` |
| Processing Model | For PDF analysis | `gpt-4o` |
| Tree Search Model | For retrieval | `gpt-4o-mini` |
| Answer Model | For Q&A | `gpt-4o` |

### Processing Modes

- **Text Mode**: Standard processing with text extraction
- **VL Mode**: Visual mode with page images (slower but more comprehensive)

## 📊 How PageIndex Works

### Architecture Overview

```
PDF Document
     ↓
[PDF Parser] → Extract text and metadata
     ↓
[TOC Detection] → Find table of contents
     ↓
[Structure Analyzer] → Generate hierarchical tree
     ↓
[Node Summarizer] → Create section summaries
     ↓
[Tree Search Engine] → LLM-powered reasoning
     ↓
[Q&A Generator] → Final answer with references
```

### Detailed Processing Pipeline

When you process a PDF, PageIndex follows a sophisticated multi-stage pipeline to build an intelligent document structure. Here's what happens behind the scenes:

#### Stage 1: Document Parsing 📄
- **Step**: `Parsing PDF...`
- **Description**: Extracts all text content from the PDF and tokenizes it by page
- **Output**: List of pages with text content and token counts
- **Duration**: Typically 5-10 seconds for a 100-page document

#### Stage 2: TOC Detection 🔍
- **Step**: `start find_toc_pages`
- **Description**: Scans pages to locate the table of contents section
- **Process**:
  - Checks pages sequentially (default up to 50 pages or until TOC found)
  - Uses LLM to detect if a page contains a table of contents
  - Returns list of TOC pages
- **Decision Point**:
  - If **TOC found**: Continues to Stage 3
  - If **No TOC found**: Jumps to Stage 7 (content-based structure generation)

#### Stage 3: TOC Content Extraction 📋
- **Step**: `start toc_extractor`
- **Description**: Extracts raw table of contents content from detected TOC pages
- **Process**:
  - Concatenates TOC content from all detected TOC pages
  - Uses LLM to parse and format the content
- **Output**: Structured TOC text

#### Stage 4: Page Index Detection 📍
- **Step**: `start detect_page_index`
- **Description**: Analyzes the TOC to determine if it contains page numbers
- **Process**:
  - Uses LLM to detect presence of page numbers in the TOC
  - Returns `yes` or `no` decision
- **Decision Point**:
  - If **index found**: Uses Stage 5A (structured TOC processing)
  - If **index not found**: Uses Stage 5B (search-based TOC processing)

#### Stage 5A: Structured TOC Processing (With Page Numbers) ✨
- **Steps**:
  - `start toc_transformer`
  - `Processing TOC with existing page numbers...`
- **Description**: Transforms TOC into a structured tree using existing page references
- **Process**:
  - Converts TOC to JSON format
  - Maps each section to its physical page number
  - Creates hierarchical structure
- **Accuracy Check**:
  - `start verify_toc`
  - Validates each section appears on its assigned page
  - If accuracy < 60% or major errors found: Falls back to Stage 5B
  - If errors < 40%: Attempts `start fix_incorrect_toc` (up to 3 retries)

#### Stage 5B: Search-Based TOC Processing (Without Page Numbers) 🔎
- **Steps**:
  - `Processing TOC without page numbers...`
  - `start generate_toc_init`
  - `start generate_toc_continue`
- **Description**: Finds actual page locations for each TOC section using LLM search
- **Process**:
  - For each TOC section, searches through pages to find where it appears
  - Uses fuzzy matching to locate section titles
  - Builds page-to-section mapping
- **Duration**: 2-5 minutes depending on document complexity

#### Stage 5C: Content-Based Structure Generation 📝
- **Step**: `No TOC found, generating structure from content...`
- **Description**: When no TOC exists, generates structure by analyzing content directly
- **Process**:
  - Scans document content to identify major sections
  - Uses LLM to determine document hierarchy
  - Creates tree structure from content patterns
- **Duration**: 3-7 minutes for complex documents

#### Stage 6: Title Verification ✅
- **Step**: `check_title_appearance_in_start_concurrent`
- **Description**: Verifies that each section title actually appears at its assigned starting page
- **Process**:
  - Concurrent verification of all section titles
  - Uses fuzzy matching to handle formatting variations
  - Marks sections with `physical_index: None` if verification fails

#### Stage 7: Tree Post-Processing 🌳
- **Step**: `post_processing`
- **Description**: Converts flat section list into hierarchical tree structure
- **Process**:
  - Determines parent-child relationships based on indentation/level
  - Calculates start/end page ranges for each section
  - Filters out invalid sections

#### Stage 8: Large Node Recursion 🔄
- **Steps**:
  - `Preparing page contents...`
  - `Grouping pages for processing...`
- **Description**: For very large sections, creates sub-trees recursively
- **Process**:
  - Identifies sections exceeding token/page thresholds
  - Recursively processes each large section
  - Creates nested tree structure
- **Duration**: Additional 1-3 minutes for documents with many large sections

#### Stage 9: Node Enhancement ✨
- **Optional Steps**:
  - Adding node IDs
  - Adding node text content
  - `start generate_summaries_for_structure`
- **Description**: Enriches the tree with additional metadata
- **Features**:
  - **Node IDs**: Unique identifiers for each section
  - **Node Text**: Full text content for each section
  - **Summaries**: AI-generated summaries of each section
  - **Document Description**: Overall document summary

### Processing Timeline

| Document Type | Pages | TOC Present | Timeline |
|--------------|-------|-------------|----------|
| Simple Report | <50 | Yes | 30-60 seconds |
| Academic Paper | 50-100 | Yes | 1-2 minutes |
| Complex Manual | 100-200 | Yes | 2-5 minutes |
| No TOC Document | Any | No | 3-7 minutes |

### What You'll See

During processing, the application shows:
- **Progress indicators** for each stage
- **Real-time logs** with stage names (e.g., "start find_toc_pages")
- **API call logs** showing LLM interactions
- **Accuracy metrics** for TOC verification
- **Error messages** if stages fail and fallback to alternatives

### Fallback Mechanisms

PageIndex is designed to be robust with multiple fallback strategies:

1. **TOC Processing Fallback**: If structured TOC fails → Search-based TOC → Content-based
2. **Verification Failure**: If verification accuracy < 60% → Try different processing mode
3. **Large Node Handling**: If sections are too large → Recursive subdivision
4. **Missing Page References**: If page numbers missing → LLM-assisted page detection

### Workflow Summary

1. **Parse PDF** → Extract text from all pages
2. **Find TOC** → Locate table of contents (or skip if none)
3. **Extract TOC** → Get raw TOC content
4. **Detect Page Numbers** → Check if TOC has page references
5. **Process Structure** → Build hierarchical tree (3 different modes)
6. **Verify Accuracy** → Ensure section-page mappings are correct
7. **Post-Process** → Create final tree structure
8. **Enhance** → Add IDs, text, summaries (optional)

## 🧪 Use Cases

### Ideal For

- 📈 **Financial Reports**: Analyze annual reports, earnings, 10-K forms
- 📚 **Academic Papers**: Navigate research papers and textbooks
- ⚖️ **Legal Documents**: Review contracts, regulations, case studies
- 🔧 **Technical Manuals**: Query equipment guides and specifications
- 📋 **Long Documents**: Any content exceeding LLM context limits

### Not Recommended For

- Very short documents (< 5 pages)
- Image-only PDFs (without text)
- Documents with complex layouts (tables, forms)

## 🚨 Troubleshooting

### Common Issues

**Q: Processing is very slow**
```
A: Use smaller models (e.g., qwen2.5:14b) or enable text-only mode
```

**Q: API rate limit errors**
```
A: Reduce batch size or implement delays between requests
```

**Q: Low accuracy on answers**
```
A: Check if the document was fully processed, try different models
```

**Q: VL mode not working**
```
A: Ensure document was processed with VL mode enabled
```

### Logs Location

Check the **API Logs** section in the interface for detailed error information.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## 📄 License

This project is licensed under the MIT License - see the file for details.

## 🙏 Acknowledgments

- **PageIndex Technology**: Developed by [VectifyAI](https://github.com/VectifyAI/PageIndex)
- **Gradio**: For the excellent interface framework
- **OpenAI**: For powerful language models

## 📞 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section above
2. Review the API logs in the application
3. Open an issue in the repository

---

<div align="center">

**Built with ❤️ using PageIndex Technology**

[⭐ Star this repo if you find it useful! ⭐]

</div>
