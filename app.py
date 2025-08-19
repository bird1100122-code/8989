
import streamlit as st
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="五花色 AI 助手 · 手機友好（集成 + 建議模式 + 預設方案）", layout="wide")

# ================== 類別定義 ==================
LABELS = ["紅心","方塊","黑桃","梅花","王"]
EMOJI  = {"紅心":"♥️","方塊":"♦️","黑桃":"♠️","梅花":"♣️","王":"🃏"}

# ================== 狀態 ==================
if "history" not in st.session_state:
    st.session_state.history = []
if "model" not in st.session_state:
    st.session_state.model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42
    )

# ================== Sidebar ==================
with st.sidebar:
    st.header("⚙️ 設定")
    preset = st.selectbox("快速選擇預設參數", ["自訂","極端保守（觀望為主）","極端敢衝（常出手）"])

    look_back = st.slider("訓練視窗（用幾局預測下一局）", 3, 30, 8, 1)
    topn = st.slider("Top‑N 建議數量", 1, 3, 2, 1)

    st.markdown("###### 集成權重 / 校準 / 門檻")
    alpha = st.slider("RF 權重 α", 0.0, 1.0, 0.6, 0.05)
    temperature = st.slider("溫度縮放 T", 0.8, 2.0, 1.1, 0.05)
    laplace = st.slider("馬可夫平滑", 0.0, 2.0, 1.0, 0.1)
    conf_thresh = st.slider("基準門檻", 0.20, 0.70, 0.30, 0.01)

    st.markdown("###### 建議模式")
    mode = st.selectbox("選擇模式", ["自適應","嚴格（用門檻）","寬鬆（永遠給 Top‑1）"])

    st.markdown("###### 顯示")
    show_road = st.toggle("顯示簡易大路（手機建議關閉）", value=False)

    st.markdown("---")
    if st.button("清除紀錄 / 重置"):
        st.session_state.history = []

def apply_preset(preset, look_back, topn, alpha, T, laplace, thresh, mode):
    if preset == "極端保守（觀望為主）":
        look_back = max(look_back, 10)
        topn = 1
        alpha = 0.55
        T = 1.2
        laplace = 1.0
        thresh = 0.50
        mode = "嚴格（用門檻）"
    elif preset == "極端敢衝（常出手）":
        look_back = min(look_back, 6)
        topn = max(topn, 2)
        alpha = 0.45
        T = 0.9
        laplace = 0.5
        thresh = 0.20
        mode = "寬鬆（永遠給 Top‑1）"
    return look_back, topn, alpha, T, laplace, thresh, mode

look_back, topn, alpha, temperature, laplace, conf_thresh, mode = apply_preset(
    preset, look_back, topn, alpha, temperature, laplace, conf_thresh, mode
)

st.title("🎴 五花色 AI 預測（RF + 馬可夫 集成）")

# ================== 按鍵（2×2+1 手機友好） ==================
row1 = st.columns(2)
if row1[0].button(f"{EMOJI['紅心']} 紅心", use_container_width=True):
    st.session_state.history.append("紅心")
if row1[1].button(f"{EMOJI['方塊']} 方塊", use_container_width=True):
    st.session_state.history.append("方塊")

row2 = st.columns(2)
if row2[0].button(f"{EMOJI['黑桃']} 黑桃", use_container_width=True):
    st.session_state.history.append("黑桃")
if row2[1].button(f"{EMOJI['梅花']} 梅花", use_container_width=True):
    st.session_state.history.append("梅花")

if st.button(f"{EMOJI['王']} 王", use_container_width=True):
    st.session_state.history.append("王")

# ================== 已開紀錄 ==================
st.markdown("#### 📜 已開紀錄（最近 60）")
if st.session_state.history:
    st.write(" ".join(EMOJI[x] for x in st.session_state.history[-60:]))
else:
    st.caption("尚無紀錄")

# ================== 集成預測邏輯 ==================
name_to_id = {n:i for i,n in enumerate(LABELS)}

def make_dataset(seq, look_back=6):
    X, y = [], []
    for i in range(len(seq)-look_back):
        X.append([name_to_id[ch] for ch in seq[i:i+look_back]])
        y.append(name_to_id[seq[i+look_back]])
    return np.array(X), np.array(y)

def markov_probs(seq, laplace=1.0):
    counts = {n:{m:laplace for m in LABELS} for n in LABELS}
    for a,b in zip(seq, seq[1:]):
        counts[a][b]+=1
    last = seq[-1]
    tot = sum(counts[last].values())
    return {m:counts[last][m]/tot for m in LABELS}

def softmax(x, T=1.0):
    x = np.array(x)/T
    e = np.exp(x - np.max(x))
    return e/e.sum()

def entropy(pairs):
    p = np.array([p for _,p in pairs], dtype=float)
    return float(-(p*np.log(p+1e-12)).sum())

if len(st.session_state.history) >= look_back+3:
    X, y = make_dataset(st.session_state.history, look_back)
    if len(np.unique(y))>1:
        st.session_state.model.fit(X,y)
        rf_proba = st.session_state.model.predict_proba(
            np.array([[name_to_id[ch] for ch in st.session_state.history[-look_back:]]])
        )[0]
    else:
        rf_proba = np.ones(len(LABELS))/len(LABELS)
    rf_proba = softmax(rf_proba, T=temperature)
    mk_proba_dict = markov_probs(st.session_state.history, laplace=laplace)
    mk_proba = np.array([mk_proba_dict[n] for n in LABELS])
    mk_proba = softmax(mk_proba, T=temperature)
    all_probs = alpha*rf_proba + (1-alpha)*mk_proba
    pairs = [(LABELS[i],all_probs[i]) for i in range(len(LABELS))]
    pairs.sort(key=lambda x:x[1], reverse=True)
    best_label, best_p = pairs[0]

    if mode=="寬鬆（永遠給 Top‑1）":
        st.success(f"建議：**{EMOJI[best_label]} {best_label}**　信心：`{best_p:.2f}`")
    elif mode=="嚴格（用門檻）":
        if best_p>=conf_thresh:
            st.success(f"建議：**{EMOJI[best_label]} {best_label}**　信心：`{best_p:.2f}`")
        else:
            st.warning(f"信心不足（{best_p:.2f} < {conf_thresh:.2f}），建議觀望。")
    else:
        H = entropy(pairs)
        dyn_thresh = max(0.20, conf_thresh - 0.10*(1.2-min(H,1.2)))
        if best_p>=dyn_thresh:
            st.success(f"建議：**{EMOJI[best_label]} {best_label}**　信心：`{best_p:.2f}`（動態門檻：{dyn_thresh:.2f}）")
        else:
            st.warning(f"信心不足（{best_p:.2f} < {dyn_thresh:.2f}），建議觀望。")

    st.markdown("#### 🔮 Top‑N 建議")
    for lab,p in pairs[:topn]:
        st.write(f"{EMOJI[lab]} {lab}：`{p:.2f}`")
else:
    st.info("請先輸入更多局數後再進行預測。")
