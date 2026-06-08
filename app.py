"""
我的第二大脑 - 私人知识库问答系统
===============================
技术栈：Streamlit + pdfplumber/PyMuPDF + BM25/TF-IDF + numpy + DeepSeek API
"""

import streamlit as st
import re
import os
import json
import shutil
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------------------
# 常量配置
# ---------------------------------------------------------------------------
DATA_DIR = "./kb_data"
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")
CHUNKS_FILE = os.path.join(DATA_DIR, "chunks.json")
VECTORS_FILE = os.path.join(DATA_DIR, "vectors.npy")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")            # PDF 原文件存储目录
PDF_MANIFEST = os.path.join(DATA_DIR, "pdfs.json")   # PDF 文件清单
CHUNK_SIZE = 300                # 每块约300字
CHUNK_OVERLAP = 50              # 相邻块重叠50字，防止信息被截断
TOP_K = 5                       # 具体问题检索 top-K
BROAD_TOP_K = 30                # 宽泛问题（简述/总结全书）检索更多块
BROAD_UNIFORM_K = 10            # 宽泛问题额外均匀抽取的块数
VECTOR_DIM = 500                # TF-IDF 特征维度

# 宽泛/总结类问题关键词（命中时自动使用更多检索块）
BROAD_KEYWORDS = [
    "简述", "总结", "概括", "概述", "综述", "归纳",
    "全书", "整本书", "整本",
    "全部内容", "主要内容",
    "目录", "大纲", "纲要", "梗概", "要点",
    "overview", "summary", "summarize", "outline",
]

# 数学/解题类问题关键词（命中时启用思维链推理，检索更多上下文）
MATH_KEYWORDS = [
    # 高中数学核心词汇
    "解", "求", "计算", "证明", "推导", "化简", "求值", "求解",
    "方程", "不等式", "函数", "导数", "积分", "极限", "微分",
    "数列", "向量", "矩阵", "概率", "统计", "分布",
    "几何", "面积", "体积", "周长", "角度", "平行", "垂直", "相似",
    "公式", "定理", "题", "题目", "练习", "习题",
    "三角函数", "对数", "指数", "幂", "根式",
    "单调性", "奇偶性", "周期性", "对称性",
    "最大值", "最小值", "值域", "定义域",
    "离心率", "渐近线", "焦点", "准线",
    "排列", "组合", "二项式",
    "参数方程", "极坐标", "复数",
    "solve", "calculate", "compute", "prove", "derive",
    "equation", "function", "integral", "derivative",
]
MATH_TOP_K = 15                 # 数学问题检索更多相关块

# 高中数学常见解题方法（用于 prompt 提示 AI）
MATH_METHODS_HINT = (
    "高中数学常用解题方法包括但不限于："
    "配方法、换元法、待定系数法、数形结合、"
    "分类讨论、构造函数、分离参数、"
    "错位相减、裂项相消、倒序相加、"
    "判别式法、韦达定理、"
    "坐标法、向量法、几何直观法"
)

# ---------------------------------------------------------------------------
# 1a. 数学公式提取后修复增强
# ---------------------------------------------------------------------------
# 常见数学符号映射（PDF 提取时常被破坏的模式）
_MATH_FIXES = [
    # 上下标
    (r'(?<=[a-zA-Z0-9)])\s*\^\s*\{?\s*(\d+)\s*\}?', r'^{\1}'),
    (r'(?<=[a-zA-Z])\s*[‚_][\s{]*(\d+)[\s}]*', r'_{\1}'),
    # 常见函数名前后加空格
    (r'\b(sin|cos|tan|log|ln|lg|lim|max|min|sqrt)\b', r' \1 '),
    # 清理多余空格
    (r'\s{2,}', r' '),
]


def _enhance_math_text(text):
    """对提取的文本进行数学公式修复增强。"""
    for pattern, repl in _MATH_FIXES:
        try:
            text = re.sub(pattern, repl, text)
        except Exception:
            pass
    return text


# ---------------------------------------------------------------------------
# 1b. PDF 文本提取 + OCR 降级（三引擎）
# ---------------------------------------------------------------------------
def _is_too_sparse(pages):
    """判断提取文本是否过于稀疏（扫描件特征）。"""
    if not pages:
        return True
    total = sum(len(t) for _, t in pages)
    return total / len(pages) < 30


_OCR_READER = None  # 模块级缓存，避免重复加载模型


def _get_ocr_reader():
    """获取（或创建）EasyOCR reader，仅首次需要下载模型。"""
    global _OCR_READER
    if _OCR_READER is None:
        import easyocr
        _OCR_READER = easyocr.Reader(["ch_sim", "en"], gpu=False)
    return _OCR_READER


def _ocr_page(page, page_num):
    """用 fitz 渲染 PDF 页为图片 → EasyOCR 识别。"""
    import fitz
    pix = page.get_pixmap(dpi=200)
    img_bytes = pix.tobytes("png")
    reader = _get_ocr_reader()
    results = reader.readtext(img_bytes, detail=1, paragraph=True)
    lines = []
    for r in results:
        if isinstance(r, (list, tuple)) and len(r) >= 3:
            text, conf = r[1], r[2]
            if conf > 0.3:
                lines.append(text)
    return "\n".join(lines)


def _ocr_full_pdf(pdf_bytes):
    """逐页 OCR 扫描版 PDF。"""
    import fitz
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    prog = st.progress(0, text="📸 OCR 识别中（可能需要几分钟）……")
    try:
        for i in range(len(doc)):
            text = _ocr_page(doc[i], i + 1)
            if text:
                text = _enhance_math_text(text)
                pages.append((i + 1, text))
            prog.progress((i + 1) / len(doc), text=f"📸 OCR 第 {i+1}/{len(doc)} 页")
    finally:
        doc.close()
        prog.empty()
    return pages


def extract_text_from_pdf(pdf_file):
    """
    三引擎自动降级提取 PDF 文本：
    ① pdfplumber（文字PDF，布局最佳）
    ② PyMuPDF 文本（文字PDF备选）
    ③ EasyOCR（扫描版PDF）
    """
    pdf_bytes = pdf_file.read()

    # ---- 引擎1：pdfplumber ----
    try:
        import pdfplumber, io
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            p1 = []
            for i, page in enumerate(pdf.pages):
                t = page.extract_text()
                if t and t.strip():
                    p1.append((i + 1, _enhance_math_text(t.strip())))
        if p1 and not _is_too_sparse(p1):
            return p1
    except Exception:
        pass

    # ---- 引擎2：PyMuPDF 文本 ----
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        p2 = []
        for i in range(len(doc)):
            t = doc[i].get_text()
            if t.strip():
                p2.append((i + 1, _enhance_math_text(t.strip())))
        doc.close()
        if p2 and not _is_too_sparse(p2):
            return p2
    except Exception:
        pass

    # ---- 引擎3：OCR ----
    import fitz
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        total = len(doc)
        doc.close()
        if total > 0:
            st.info("📸 检测到可能是扫描版 PDF，正在使用 OCR 识别……")
            ocr_result = _ocr_full_pdf(pdf_bytes)
            if ocr_result:
                return ocr_result
    except Exception:
        pass

    st.error("❌ 所有引擎均无法提取文本，请检查 PDF 文件。")
    return []

# ---------------------------------------------------------------------------
# 2. 文本分块（带重叠）
# ---------------------------------------------------------------------------
# 章节标题检测正则（支持中英文）
_CHAPTER_PATTERN = re.compile(
    r"^(?:(?:第[\u4e00-\u9fff\d]+[章节篇部]|"
    r"Chapter\s+\d+|Section\s+\d+|Part\s+\d+|"
    r"\d+[\.\、\．]\s*(?:[A-Z\u4e00-\u9fff]))"
    r"[^。\n]{0,40})",
    re.IGNORECASE,
)


def _detect_section(text):
    """从文本开头检测章节标题，返回标题字符串或 None。"""
    m = _CHAPTER_PATTERN.match(text.strip())
    return m.group(0).strip() if m else None


def _is_math_expression(text):
    """检测文本是否是数学表达式（含有等号/运算符/函数名）。"""
    return bool(re.search(r'[\+\-\*\/\=\\^\{\}_√∫π∞∑∏]|\\frac|\\sqrt|\\[a-z]+', text))


def split_into_chunks(pages, source_name):
    """
    将 [(页码, 文本)] 按自然段落 / 固定长度切块，相邻块之间带重叠。
    自动提取章节标题作为元数据（section 字段）。
    保护数学表达式不被截断。
    """
    chunks = []
    current_section = ""

    for page_num, text in pages:
        # 先按数学表达式保护规则分段：尽量在句号/分号处分割，不要在公式中间切
        paragraphs = re.split(r"\n\s*\n", text)
        buffer = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            section = _detect_section(para)
            if section:
                current_section = section

            # 如果当前段落含数学公式，尝试在句号处进一步切分而非公式中间
            if _is_math_expression(para) and len(para) > CHUNK_SIZE:
                # 按句号分割，但保护数学表达式中的句号
                sub_parts = re.split(r'(?<=[。！？；])\s*', para)
            else:
                sub_parts = [para]

            for part in sub_parts:
                part = part.strip()
                if not part:
                    continue
                if len(buffer) + len(part) < CHUNK_SIZE:
                    buffer += "\n" + part if buffer else part
                else:
                    if buffer:
                        chunks.append({
                            "text": buffer,
                            "source": source_name,
                            "page": page_num,
                            "section": current_section,
                        })
                    overlap = buffer[-CHUNK_OVERLAP:] if len(buffer) > CHUNK_OVERLAP else ""
                    buffer = (overlap + "\n" + part) if overlap else part

        if buffer:
            chunks.append({
                "text": buffer,
                "source": source_name,
                "page": page_num,
                "section": current_section,
            })

    return chunks

# ---------------------------------------------------------------------------
# 3. 分词 + 向量化
# ---------------------------------------------------------------------------
def _tokenize(texts):
    import jieba
    return [" ".join(jieba.cut(t)) for t in texts]


def compute_embeddings(texts):
    if not texts:
        return None, []
    v = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", max_features=VECTOR_DIM)
    tokenized = _tokenize(texts)
    tfidf = v.fit_transform(tokenized)
    dense = tfidf.toarray()
    norms = (dense ** 2).sum(axis=1) ** 0.5
    norms[norms == 0] = 1.0
    return v, (dense / norms.reshape(-1, 1)).tolist()


def embed_query(question, vectorizer):
    tok = _tokenize([question])
    dense = vectorizer.transform(tok).toarray()[0]
    norm = (dense ** 2).sum() ** 0.5
    return (dense / norm).tolist() if norm > 0 else dense.tolist()

# ---------------------------------------------------------------------------
# 3.5 BM25 关键词检索（作为 TF-IDF 的补充）
# ---------------------------------------------------------------------------
def bm25_score(query_tokens, doc_tokens, avg_doc_len, idf_map, doc_len):
    k1 = 1.5
    b = 0.75
    score = 0.0
    for qt in set(query_tokens):
        if qt not in idf_map:
            continue
        idf = idf_map[qt]
        freq = doc_tokens.count(qt)
        score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * doc_len / avg_doc_len))
    return score


def build_bm25_index(texts):
    import math
    tokenized = _tokenize(texts)
    tokenized_docs = [t.split() for t in tokenized]
    n_docs = len(tokenized_docs)
    avg_doc_len = sum(len(d) for d in tokenized_docs) / max(n_docs, 1)
    doc_freq = {}
    for doc in tokenized_docs:
        for word in set(doc):
            doc_freq[word] = doc_freq.get(word, 0) + 1
    idf_map = {word: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
               for word, freq in doc_freq.items()}
    return tokenized_docs, avg_doc_len, idf_map


def hybrid_retrieve(question, chunks, vectors, top_k=TOP_K):
    """
    混合检索：TF-IDF 余弦相似度 + BM25 关键词匹配，综合排序。
    返回 [(chunk, score), ...]
    """
    import numpy as np
    texts = [c["text"] for c in chunks]

    vec, _ = compute_embeddings(texts)
    if vec is None:
        return []
    q_vec = embed_query(question, vec)
    vectors_np = np.array(vectors, dtype=np.float32)
    tfidf_scores = np.dot(vectors_np, np.array(q_vec, dtype=np.float32))

    q_tokens = _tokenize([question])[0].split()
    if q_tokens:
        tokenized_docs, avg_doc_len, idf_map = build_bm25_index(texts)
        bm25_scores = np.array([
            bm25_score(q_tokens, tokenized_docs[i], avg_doc_len, idf_map, len(tokenized_docs[i]))
            for i in range(len(texts))
        ], dtype=np.float32)
    else:
        bm25_scores = np.zeros(len(texts), dtype=np.float32)

    # 归一化后加权融合
    tfidf_min, tfidf_max = tfidf_scores.min(), tfidf_scores.max()
    tfidf_norm = ((tfidf_scores - tfidf_min) / (tfidf_max - tfidf_min)) if tfidf_max > tfidf_min else np.zeros_like(tfidf_scores)

    bm25_min, bm25_max = bm25_scores.min(), bm25_scores.max()
    bm25_norm = ((bm25_scores - bm25_min) / (bm25_max - bm25_min)) if bm25_max > bm25_min else np.zeros_like(bm25_scores)

    combined = 0.6 * tfidf_norm + 0.4 * bm25_norm
    top_indices = np.argsort(combined)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if combined[idx] > 0:
            results.append((chunks[idx], float(combined[idx])))
    return results

# ---------------------------------------------------------------------------
# 4. 知识库持久化
# ---------------------------------------------------------------------------
def load_knowledge_base():
    if not os.path.exists(CHUNKS_FILE) or not os.path.exists(VECTORS_FILE):
        return [], []
    try:
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        import numpy as np
        vectors = np.load(VECTORS_FILE).tolist()
        return chunks, vectors
    except Exception:
        return [], []


def save_knowledge_base(chunks, vectors):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    import numpy as np
    np.save(VECTORS_FILE, np.array(vectors, dtype=np.float32))


def clear_knowledge_base():
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)


def get_kb_summary():
    chunks, _ = load_knowledge_base()
    if not chunks:
        return 0, [], []
    sources = sorted(set(c["source"] for c in chunks))
    return len(chunks), sources, get_saved_pdfs()


# ---------------------------------------------------------------------------
# 5.5 PDF 文件存储与读取
# ---------------------------------------------------------------------------
def save_pdf_file(uploaded_file):
    """将上传的 PDF 文件保存到本地，返回保存后的文件名（去重）。"""
    os.makedirs(PDF_DIR, exist_ok=True)
    manifest = {}
    if os.path.exists(PDF_MANIFEST):
        try:
            with open(PDF_MANIFEST, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    name = uploaded_file.name
    # 如果同名文件已存在且内容相同，跳过
    if name in manifest and os.path.exists(manifest[name]):
        return name

    # 保存到 pdfs 目录
    save_path = os.path.join(PDF_DIR, name)
    # 处理重名
    base, ext = os.path.splitext(name)
    counter = 1
    while os.path.exists(save_path):
        save_path = os.path.join(PDF_DIR, f"{base}_{counter}{ext}")
        counter += 1
    actual_name = os.path.basename(save_path)

    uploaded_file.seek(0)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.read())

    manifest[actual_name] = save_path
    with open(PDF_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return actual_name


def get_saved_pdfs():
    """获取已保存的 PDF 文件列表，返回 [(显示名, 文件路径), ...]。"""
    if not os.path.exists(PDF_MANIFEST):
        return []
    try:
        with open(PDF_MANIFEST, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        result = []
        for name, path in manifest.items():
            if os.path.exists(path):
                result.append((name, path))
        return result
    except Exception:
        return []


def read_pdf_bytes(pdf_path):
    """读取 PDF 文件为 bytes。"""
    with open(pdf_path, "rb") as f:
        return f.read()


def get_pdf_viewer_html(pdf_path, height=600):
    """生成 PDF 在线阅读的 HTML（使用 PDF.js 嵌入）。"""
    import base64
    with open(pdf_path, "rb") as f:
        pdf_base64 = base64.b64encode(f.read()).decode()
    return f"""
        <iframe src="data:application/pdf;base64,{pdf_base64}"
                width="100%" height="{height}px"
                style="border:none;border-radius:8px;">
        </iframe>
    """

# ---------------------------------------------------------------------------
# 5. API Key 持久化
# ---------------------------------------------------------------------------
def load_api_key():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                return cfg.get("api_key", "")
        except Exception:
            return ""
    return ""


def save_api_key(api_key):
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump({"api_key": api_key}, f, ensure_ascii=False)
    except Exception as e:
        st.error(f"❌ 保存 API Key 失败：{e}")

# ---------------------------------------------------------------------------
# 6. 文档处理
# ---------------------------------------------------------------------------
def process_documents(uploaded_files):
    old_chunks, old_vectors = load_knowledge_base()
    new_chunks = []
    total_pages = 0

    progress_bar = st.progress(0, text="开始处理……")
    for idx, uploaded_file in enumerate(uploaded_files):
        pdf_name = uploaded_file.name
        st.info(f"📄 正在处理：{pdf_name}")
        pages = extract_text_from_pdf(uploaded_file)
        if not pages:
            st.warning(f"⚠️ {pdf_name} 未能提取到文本，已跳过。")
            continue
        total_pages += len(pages)
        chunks = split_into_chunks(pages, pdf_name)
        new_chunks.extend(chunks)
        progress_bar.progress(
            (idx + 1) / len(uploaded_files),
            text=f"已处理 {idx+1}/{len(uploaded_files)}：{pdf_name}（{len(chunks)} 个文本块）"
        )

    if not new_chunks:
        st.warning("⚠️ 没有提取到任何有效文本，请检查 PDF 文件。")
        progress_bar.empty()
        return

    # 保存 PDF 原文件
    for uploaded_file in uploaded_files:
        save_pdf_file(uploaded_file)

    all_chunks = old_chunks + new_chunks
    all_texts = [c["text"] for c in all_chunks]

    with st.spinner(f"🧠 正在向量化 {len(all_texts)} 个文本块……"):
        _, all_vectors = compute_embeddings(all_texts)

    save_knowledge_base(all_chunks, all_vectors)
    progress_bar.empty()
    st.success(f"✅ 成功处理 {len(uploaded_files)} 个文件，共 {total_pages} 页，"
               f"{len(new_chunks)} 个新文本块已加入知识库（共 {len(all_chunks)} 块）！")

# ---------------------------------------------------------------------------
# 7. 回答问题
# ---------------------------------------------------------------------------
def _is_broad_question(question):
    """检测是否为宽泛/总结类问题，是则返回 True。"""
    q = question.lower()
    return any(kw in q for kw in BROAD_KEYWORDS)


def _is_math_problem(question):
    """检测是否为数学/解题类问题，是则返回 True。"""
    q = question.lower()
    has_math_kw = any(kw in q for kw in MATH_KEYWORDS)
    has_math_chars = bool(re.search(r'[\d\+\-\*\/\=\^√∫π∞∑∏≤≥±×÷⊥∥∠△□°′″]', q))
    has_math_pattern = bool(re.search(r'(?:已知|设|若|当.*时|求证|求.*值|求.*范围|证明|判断|化简)', q))
    # 含数字和运算词
    has_num_and_op = bool(re.search(r'\d', q)) and bool(re.search(r'[求解证]', q))
    return has_math_kw or has_math_chars or has_math_pattern or has_num_and_op


def _expand_math_query(question):
    """
    对数学问题生成扩展查询（补充相关术语），提高检索覆盖率。
    返回原始问题 + 扩展关键词拼接的查询字符串。
    """
    expansions = []
    q = question.lower()

    # 方程相关
    if any(kw in q for kw in ['方程', '等式', '未知数']):
        expansions.extend(['解方程', '等式', '移项', '合并同类项', '系数化为1'])
    # 函数相关
    if any(kw in q for kw in ['函数', '定义域', '值域', '单调']):
        expansions.extend(['函数定义', '定义域', '值域', '单调性', '奇偶性'])
    # 导数相关
    if any(kw in q for kw in ['导数', '求导', '极值', '切线']):
        expansions.extend(['导数公式', '求导法则', '极值', '单调性', '切线方程'])
    # 三角函数
    if any(kw in q for kw in ['三角', 'sin', 'cos', 'tan', '正弦', '余弦']):
        expansions.extend(['三角函数公式', '诱导公式', '和差公式', '倍角公式'])
    # 数列
    if any(kw in q for kw in ['数列', '等差', '等比', '通项']):
        expansions.extend(['等差数列', '等比数列', '通项公式', '求和公式'])
    # 不等式
    if any(kw in q for kw in ['不等式', '大于', '小于']):
        expansions.extend(['不等式性质', '基本不等式', '均值不等式'])
    # 几何
    if any(kw in q for kw in ['几何', '面积', '体积', '平行', '垂直', '三角形']):
        expansions.extend(['几何公式', '面积公式', '体积公式', '定理'])
    # 向量
    if '向量' in q:
        expansions.extend(['向量运算', '向量平行', '向量垂直', '数量积'])
    # 概率统计
    if any(kw in q for kw in ['概率', '统计', '排列', '组合']):
        expansions.extend(['概率公式', '排列组合', '期望', '方差'])

    if expansions:
        # 去重后拼接
        seen = set()
        unique = []
        for e in expansions:
            if e not in seen and e not in q:
                seen.add(e)
                unique.append(e)
        if unique:
            return question + ' ' + ' '.join(unique)
    return question


def _uniform_sample(chunks, n):
    """
    从 chunks 中均匀抽取 n 个，确保覆盖全书不同位置。
    返回抽取的索引列表。
    """
    if len(chunks) <= n:
        return list(range(len(chunks)))
    step = len(chunks) / n
    return [min(int(i * step), len(chunks) - 1) for i in range(n)]


def answer_question(question, api_key):
    chunks, vectors = load_knowledge_base()
    if not chunks:
        return None, [], []

    is_broad = _is_broad_question(question)
    is_math = _is_math_problem(question) and not is_broad
    top_k = BROAD_TOP_K if is_broad else (MATH_TOP_K if is_math else TOP_K)

    # 数学问题：扩展查询词
    search_query = _expand_math_query(question) if is_math else question

    with st.spinner("🔍 正在检索知识库……"):
        results = hybrid_retrieve(search_query, chunks, vectors, top_k=top_k)

    if not results:
        return "没有找到相关资料。", [], []

    # 收集检索结果
    seen_indices = set()
    retrieved_texts = []
    sources_set = set()

    for chunk, score in results:
        idx = chunks.index(chunk)  # 找到原始索引
        seen_indices.add(idx)
        retrieved_texts.append(
            f"【来源：{chunk['source']}（第{chunk['page']}页）· 匹配度{score:.0%}】\n{chunk['text']}"
        )
        sources_set.add((chunk['source'], chunk['page']))

    # 宽泛问题：额外均匀抽样，覆盖全书不同章节
    if is_broad and len(chunks) > top_k:
        uniform_indices = _uniform_sample(chunks, BROAD_UNIFORM_K)
        for idx in uniform_indices:
            if idx not in seen_indices:
                seen_indices.add(idx)
                c = chunks[idx]
                sec = f"（{c.get('section', '')}）" if c.get("section") else ""
                retrieved_texts.append(
                    f"【来源：{c['source']}（第{c['page']}页）{sec}· 均匀采样】\n{c['text']}"
                )
                sources_set.add((c['source'], c['page']))

    context = "\n\n---\n\n".join(retrieved_texts)
    chunk_count = len(retrieved_texts)
    total_chunks = len(chunks)

    # 收集涉及的章节列表
    sections = sorted(set(
        c.get("section", "") for c in chunks
        if c.get("section")
    ))

    if is_broad:
        # ---- 宽泛/总结类问题 ----
        system_prompt = (
            "你是一个知识库问答助手。用户希望了解资料的全局内容。\n"
            f"下面是从知识库中检索到的 {chunk_count} 个文本片段"
            f"（知识库共 {total_chunks} 块），"
            "它们分散覆盖了全书的不同位置。\n"
            "要求：\n"
            "1. 仔细阅读所有提供的文本片段，从中提炼出全书的主要内容和框架。\n"
            "2. 按照逻辑结构（如章节顺序）组织你的回答。\n"
            "3. 如果某些章节的文本缺失或不完整，请指出「以下内容根据部分片段概括」。\n"
            "4. 必须基于参考资料回答，不要编造不存在的信息。\n"
            "5. 请用中文回答，尽量详细。\n"
            "6. 在回答末尾，列出参考的来源文档和页码。"
        )
        if sections:
            system_prompt += f"\n\n检测到的章节：{'、'.join(sections[:20] + (['……'] if len(sections) > 20 else []))}"
    elif is_math:
        # ---- 数学/解题类问题 ----
        system_prompt = (
            "你是一名经验丰富的高中数学老师。用户向你请教一道数学题。\n"
            "下面是从课本/笔记中检索到的相关文本片段，可能包含公式、定理、例题和解题方法。\n"
            "\n"
            "【你的任务】\n"
            "1. **先理解题目类型**：判断它属于哪个知识板块（函数、数列、三角、几何、概率……）。\n"
            "2. **寻找参考资料中的依据**：仔细阅读提供的课本片段，找到相关的公式、定理、例题。\n"
            "3. **制定解题策略**：根据题目特点，选择合适的解题方法。\n"
            f"4. 可参考的方法：{MATH_METHODS_HINT}。\n"
            "\n"
            "【答题要求】\n"
            "- **一步一步推理**，把你的思考过程完整写出来，像老师在黑板上板书一样清晰。\n"
            "- 每个步骤都要说明依据：用了哪个公式、哪个定理、参考了哪道例题。\n"
            "- **数学公式请用 LaTeX 格式**（行内用 $...$，独立公式用 $$...$$）。\n"
            "- 如果参考资料中有相关公式或例题，**必须引用**（标注来源页码）。\n"
            "- 如果参考资料中没有完全匹配的内容，请根据资料中的基本原理自行推导，"
            "并注明「根据资料中的XX公式/定理推导」。\n"
            "- 如果提取的公式有部分乱码，请根据上下文合理推断正确的公式形式。\n"
            "- **不要轻易放弃**——先尽力用资料中的知识来解题。\n"
            "- 如果确实完全无法解答，请明确指出缺少什么条件或哪个知识点不在资料中。\n"
            "- 最后给出清晰的答案，并列出参考的来源文档和页码。"
        )
    else:
        # ---- 一般事实性问题 ----
        system_prompt = (
            "你是一个知识库问答助手。请根据下面提供的参考资料，回答用户的问题。\n"
            "要求：\n"
            "1. 请仔细阅读所有参考资料，从中提取与问题相关的信息来回答问题。\n"
            "2. 必须基于参考资料回答，不要编造不存在的信息。\n"
            "3. 如果参考资料中能找到部分相关信息，请如实回答你所知道的，"
            "并指出哪些内容在资料中、哪些是推导得出的。\n"
            "4. 只有在参考资料**完全没有**任何相关内容时，才说「资料中没有找到相关内容」。\n"
            "5. 请用中文回答，尽量详细。\n"
            "6. 在回答末尾，列出引用的具体来源文档和页码。"
        )

    user_prompt = f"参考资料（共 {chunk_count} 个片段）：\n{context}\n\n问题：{question}"

    try:
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3 if not is_math else 0.2,
            max_tokens=8192 if is_math else 4096,
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = f"❌ API 调用失败：{e}"

    sources = sorted(sources_set, key=lambda x: (x[0], x[1]))
    # 返回所有使用的原始块
    all_chunks_used = []
    seen_used = set()
    for chunk, score in results:
        tid = id(chunk)
        if tid not in seen_used:
            seen_used.add(tid)
            all_chunks_used.append({**chunk, "score": score})
    if is_broad:
        for idx in uniform_indices:
            c = chunks[idx]
            tid = id(c)
            if tid not in seen_used:
                seen_used.add(tid)
                all_chunks_used.append({**c, "score": 0})
    return answer, sources, all_chunks_used


# ---------------------------------------------------------------------------
# 8. Streamlit UI
# ---------------------------------------------------------------------------
def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sidebar():
    with st.sidebar:
        st.markdown(
            """<h2 style="text-align:center;margin-bottom:0;">🧠 我的第二大脑</h2>
            <p style="text-align:center;color:gray;font-size:0.85rem;">私人知识库问答系统</p>""",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        doc_count, source_files, pdf_files = get_kb_summary()
        if doc_count > 0:
            st.markdown(
                f"""<div style="background:#e8f5e9;padding:12px;border-radius:10px;margin-bottom:16px;">
                <div style="font-size:0.85rem;color:#2e7d32;">📊 <b>知识库状态</b></div>
                <div style="font-size:1.2rem;font-weight:bold;color:#1b5e20;">{doc_count} 个文本块</div>
                <div style="font-size:0.8rem;color:#558b2f;">📄 {len(source_files)} 个文档</div></div>""",
                unsafe_allow_html=True,
            )

        # API Key（自动加载上次保存的）
        saved_key = load_api_key()
        api_key = st.text_input("🔑 DeepSeek API Key", type="password",
                                value=saved_key,
                                placeholder="sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
                                label_visibility="collapsed")
        col1, col2 = st.columns([3, 1])
        with col1:
            st.caption("✅ 已输入" if api_key else "⚠️ 请先输入 API Key")
        with col2:
            if st.button("💾 保存", use_container_width=True, help="保存 API Key，下次自动填入"):
                if api_key:
                    save_api_key(api_key)
                    st.success("✅ 已保存！")
                else:
                    st.warning("⚠️ API Key 不能为空")

        st.markdown("---")
        st.subheader("📂 上传知识文档")
        uploaded_files = st.file_uploader("选择 PDF 文件（可多选）", type=["pdf"],
                                          accept_multiple_files=True, label_visibility="collapsed")
        if uploaded_files:
            for f in uploaded_files:
                size_kb = len(f.getvalue()) / 1024
                st.markdown(f"<span style='font-size:0.8rem;'>📄 {f.name} ({size_kb:.0f} KB)</span>",
                            unsafe_allow_html=True)

        if st.button("🚀 处理文档", use_container_width=True, type="primary"):
            if not uploaded_files:
                st.warning("⚠️ 请先上传 PDF 文件。")
            else:
                process_documents(uploaded_files)
                st.rerun()

        st.markdown("---")
        with st.expander("⚙️ 知识库管理", expanded=False):
            if pdf_files:
                st.markdown("**📕 已保存的 PDF：**")
                for pdf_name, pdf_path in pdf_files:
                    col_a, col_b = st.columns([3, 1])
                    with col_a:
                        st.markdown(f"📄 {pdf_name}")
                    with col_b:
                        if st.button("👁️ 预览", key=f"view_{pdf_name}", use_container_width=True):
                            st.session_state["view_pdf"] = pdf_path
                            st.session_state["view_pdf_name"] = pdf_name
            if source_files:
                st.markdown("**📋 已解析文档：**")
                for s in source_files:
                    st.markdown(f"- {s}")
            col1, col2, col3 = st.columns([1, 1, 1])
            with col1:
                if st.button("🔄 刷新", use_container_width=True):
                    st.rerun()
            with col3:
                if st.button("🗑️ 清空所有", use_container_width=True, type="secondary"):
                    clear_knowledge_base()
                    st.success("✅ 知识库已清空！")
                    st.rerun()

        with st.expander("💡 新手指南", expanded=(doc_count == 0)):
            st.markdown("**三步开始使用：**\n1. ☝️ 输入 DeepSeek API Key 并点击 💾 保存\n"
                        "2. 📂 上传 PDF 文件\n3. 🚀 点击「处理文档」")

    return api_key


def _make_pdf_link(source_name):
    """如果 PDF 文件已保存，返回 (下载数据, 文件名)；否则返回 None。"""
    pdfs = get_saved_pdfs()
    for pdf_name, pdf_path in pdfs:
        if pdf_name == source_name:
            return read_pdf_bytes(pdf_path), pdf_name
        # 也匹配去掉 _1 _2 后缀的
        base = re.sub(r"_\d+(\.pdf)$", r"\1", pdf_name)
        if base == source_name:
            return read_pdf_bytes(pdf_path), pdf_name
    return None


def render_main_ui(api_key):
    doc_count, _, _ = get_kb_summary()
    st.markdown("""<div style="text-align:center;padding:0.5rem 0;">
        <h1 style="margin-bottom:0;font-size:2.2rem;">🧠 我的第二大脑</h1>
        <p style="color:gray;margin-top:0;font-size:1.05rem;">上传你的 PDF 课本 / 笔记，然后向它提问 📚</p></div>""",
                unsafe_allow_html=True)
    st.markdown("---")

    # ---- PDF 阅读器（从侧边栏预览打开）----
    if "view_pdf" in st.session_state and st.session_state.get("view_pdf"):
        pdf_path = st.session_state["view_pdf"]
        pdf_name = st.session_state.get("view_pdf_name", "文档")
        with st.container():
            col_c, col_d = st.columns([6, 1])
            with col_c:
                st.subheader(f"📕 {pdf_name}")
            with col_d:
                if st.button("✖ 关闭", use_container_width=True):
                    st.session_state["view_pdf"] = None
                    st.rerun()
            pdf_bytes = read_pdf_bytes(pdf_path)
            st.download_button("⬇️ 下载 PDF", data=pdf_bytes, file_name=pdf_name,
                               mime="application/pdf", use_container_width=True)
            pdf_viewer_html = get_pdf_viewer_html(pdf_path, height=700)
            st.components.v1.html(pdf_viewer_html, height=720)
        st.markdown("---")

    if doc_count == 0:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("""<div style="text-align:center;padding:3rem 1rem;">
                <div style="font-size:4rem;margin-bottom:1rem;">📖</div><h3>知识库为空</h3>
                <p style="color:gray;">请先在左侧边栏完成以下步骤：</p>
                <div style="text-align:left;background:#f5f5f5;padding:1.2rem;border-radius:12px;">
                1. 🔑 输入 DeepSeek API Key 并保存<br>2. 📂 上传 PDF 文件（可多选）<br>
                3. 🚀 点击「处理文档」按钮</div></div>""",
                        unsafe_allow_html=True)
        return

    # ---- 对话历史 ----
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📎 参考来源（可下载PDF）", expanded=False):
                    for src, page in msg["sources"]:
                        pdf_info = _make_pdf_link(src)
                        if pdf_info:
                            pdf_bytes, pdf_name = pdf_info
                            col_src, col_dl = st.columns([3, 1])
                            with col_src:
                                st.markdown(f"- 📄 **{src}** — 第 {page} 页")
                            with col_dl:
                                st.download_button("⬇️", data=pdf_bytes,
                                                   file_name=pdf_name,
                                                   mime="application/pdf",
                                                   key=f"dl_{src}_{page}",
                                                   use_container_width=True)
                        else:
                            st.markdown(f"- 📄 **{src}** — 第 {page} 页")
            if "raw_chunks" in msg and msg["raw_chunks"]:
                with st.expander("📖 查看检索到的原文", expanded=False):
                    for rc in msg["raw_chunks"]:
                        st.markdown(f"> **{rc['source']}** 第{rc['page']}页 (匹配度: {rc['score']:.0%})")
                        st.text(rc['text'][:200] + ("……" if len(rc['text']) > 200 else ""))

    if not api_key:
        st.warning("⚠️ 请先在左侧边栏输入并保存 DeepSeek API Key。")
        st.chat_input("💬 请输入 API Key 后即可提问……", disabled=True)
    else:
        question = st.chat_input("💬 输入你的问题，按回车发送……")
        if question:
            st.chat_message("user").markdown(question)
            st.session_state.messages.append({"role": "user", "content": question})

            with st.chat_message("assistant"):
                with st.spinner("🤔 正在检索知识库并思考答案……"):
                    answer, sources, raw_chunks = answer_question(question, api_key)
                if answer is None:
                    st.info("知识库为空，请先上传文档。")
                else:
                    st.markdown(answer)
                    if sources:
                        with st.expander("📎 参考来源（可下载PDF）", expanded=True):
                            for src, page in sources:
                                pdf_info = _make_pdf_link(src)
                                if pdf_info:
                                    pdf_bytes, pdf_name = pdf_info
                                    col_src, col_dl = st.columns([3, 1])
                                    with col_src:
                                        st.markdown(f"- 📄 **{src}** — 第 {page} 页")
                                    with col_dl:
                                        st.download_button("⬇️", data=pdf_bytes,
                                                           file_name=pdf_name,
                                                           mime="application/pdf",
                                                           key=f"dl_new_{src}_{page}",
                                                           use_container_width=True)
                                else:
                                    st.markdown(f"- 📄 **{src}** — 第 {page} 页")
                    if raw_chunks:
                        with st.expander("📖 查看检索到的原文片段", expanded=False):
                            for rc in raw_chunks:
                                st.markdown(f"> **{rc['source']}** 第{rc['page']}页 (匹配度: {rc['score']:.0%})")
                                st.text(rc['text'][:300] + ("……" if len(rc['text']) > 300 else ""))

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "raw_chunks": raw_chunks,
            })


def main():
    st.set_page_config(page_title="我的第二大脑 - 私人知识库", page_icon="🧠",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown("""<style>
        .stChatMessage {border-radius:12px!important;padding:1rem!important;margin-bottom:0.5rem!important;}
        .block-container {padding-top:1.5rem!important;padding-bottom:1rem!important;}
        .stText {font-size:0.9rem;color:#555;}</style>""",
                unsafe_allow_html=True)
    init_session_state()
    api_key = render_sidebar()
    render_main_ui(api_key)


# ---------------------------------------------------------------------------
# 启动入口（含自动安装依赖）
# ---------------------------------------------------------------------------
# pip包名 → import模块名 映射
_PACKAGE_MAP = {
    "scikit-learn": "sklearn",
    "pymupdf": "fitz",
}


def _import_name(pkg):
    """将 pip 包名转为 import 模块名。"""
    return _PACKAGE_MAP.get(pkg, pkg.replace("-", "_"))


_REQUIRED_PACKAGES = [
    "streamlit", "pymupdf", "openai", "scikit-learn",
    "jieba", "numpy", "pdfplumber", "easyocr",
]

def _install_missing_deps():
    """检查并自动安装缺失的 Python 依赖包。"""
    missing = []
    for pkg in _REQUIRED_PACKAGES:
        try:
            __import__(_import_name(pkg))
        except ImportError:
            missing.append(pkg)
    if not missing:
        return True

    print("=" * 50)
    print("🔧 检测到缺失依赖，正在自动安装……")
    print(f"   需要安装: {', '.join(missing)}")
    print("=" * 50)

    import subprocess
    import sys
    import platform
    for pkg in missing:
        print(f"  ⏳ 正在安装 {pkg}……")
        # Windows 下加 --user 避免权限问题
        cmd = [sys.executable, "-m", "pip", "install", pkg, "-q"]
        if platform.system() == "Windows":
            cmd.append("--user")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            # 重试一次（不加 --user）
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", pkg, "-q"],
                capture_output=True, text=True,
            )
        if result.returncode != 0:
            err = result.stderr.strip()[-300:]
            print(f"  ❌ {pkg} 安装失败: {err}")
            return False
        print(f"  ✅ {pkg} 安装成功")

    # 安装完成后提示重试
    print()
    print("✅ 所有依赖安装完成！正在启动应用……")
    print()
    return True


if __name__ == "__main__":
    if not os.environ.get("_AUTO_STREAMLIT"):
        # 第一次运行：安装依赖 + 启动 streamlit
        if not _install_missing_deps():
            print("❌ 依赖安装失败，请手动运行: pip install -r requirements.txt")
            import sys
            sys.exit(1)

        os.environ["_AUTO_STREAMLIT"] = "1"
        import subprocess
        import sys
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", __file__] + sys.argv[1:],
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
    else:
        main()
