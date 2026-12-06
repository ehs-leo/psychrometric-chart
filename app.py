import math
import streamlit as st
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from CoolProp.HumidAirProp import HAPropsSI

# ============================================================
# 中文字型設定（Streamlit Cloud 為 Linux 環境，需搭配 packages.txt
# 安裝 fonts-noto-cjk，本地端 Windows 則會自動使用內建中文字型）
# ============================================================
def setup_chinese_font():
    candidates = [
        "Noto Sans CJK TC", "Noto Sans TC", "Microsoft JhengHei",
        "PingFang TC", "Heiti TC", "SimHei", "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.family"] = name
            return name
    return None

FONT_NAME = setup_chinese_font()
matplotlib.rcParams["axes.unicode_minus"] = False

P_ATM = 101325.0   # Pa（標準大氣壓）
P_KPA = P_ATM / 1000.0
R_DA = 0.287055    # kJ/(kg·K) 乾空氣氣體常數
T_MIN, T_MAX = 0.0, 50.0
W_MAX = 30.0        # g/kg

st.set_page_config(page_title="空氣線圖查表教學工具", layout="wide")


# ============================================================
# 熱力性質計算（CoolProp HAPropsSI，精度高、穩定）
# ============================================================
@st.cache_data
def calc_state(db_c: float, rh_pct: float):
    T = db_c + 273.15
    R = rh_pct / 100.0
    W = HAPropsSI("W", "T", T, "P", P_ATM, "R", R) * 1000.0
    WB = HAPropsSI("Twb", "T", T, "P", P_ATM, "R", R) - 273.15
    H = HAPropsSI("H", "T", T, "P", P_ATM, "R", R) / 1000.0
    V = HAPropsSI("V", "T", T, "P", P_ATM, "R", R)
    DP = HAPropsSI("D", "T", T, "P", P_ATM, "R", R) - 273.15
    return dict(W=W, WB=WB, H=H, V=V, DP=DP)


# 可選的已知條件：顯示名稱 → (代號, 單位, 下限, 上限, 預設值, 步進, 顯示格式)
# 預設值取 DB=25°C、RH≈50% 附近，切換條件時狀態點不會跳太遠
PARAMS = {
    "乾球溫度 DB": ("T", "°C", 0.0, 50.0, 25.0, 0.5, "%.2f"),
    "相對濕度 RH": ("R", "%", 0.0, 100.0, 50.0, 1.0, "%.2f"),
    "濕球溫度 WB": ("B", "°C", 0.0, 50.0, 18.0, 0.5, "%.2f"),
    "焓值 h": ("H", "kJ/kg", 0.0, 150.0, 50.0, 1.0, "%.2f"),
    "比容 v": ("V", "m³/kg", 0.750, 0.970, 0.858, 0.001, "%.4f"),
}


@st.cache_data
def solve_rh(db_c: float, param: str, value: float):
    """由「乾球溫度＋第二參數」反算相對濕度 RH(%)。
    之後一律用 (DB, RH) 走原本的 calc_state 與繪圖，既有流程完全不用改。
    回傳 (rh, 錯誤訊息)；輸入不合理時 rh=None，由介面顯示提示。"""
    code = PARAMS[param][0]
    if code == "R":
        return value, None
    T = db_c + 273.15
    if code == "B" and value > db_c + 1e-9:
        return None, f"濕球溫度 {value:.2f}°C 不可高於乾球溫度 {db_c:.2f}°C。"
    # 先檢查落點是否在「完全乾燥 (RH=0)」與「飽和 (RH=100%)」之間，
    # 超出時 CoolProp 可能報錯或給出無意義的 RH，先擋下來比較清楚
    unit_scale = {"B": 1.0, "H": 1000.0, "V": 1.0}[code]
    to_si = (lambda x: x + 273.15) if code == "B" else (lambda x: x * unit_scale)
    out_name = {"B": "Twb", "H": "H", "V": "V"}[code]
    lo = HAPropsSI(out_name, "T", T, "P", P_ATM, "R", 0.0)
    hi = HAPropsSI(out_name, "T", T, "P", P_ATM, "R", 1.0)
    x = to_si(value)
    if x < lo - 1e-9 or x > hi + 1e-9:
        f = (lambda v: v - 273.15) if code == "B" else (lambda v: v / unit_scale)
        unit = PARAMS[param][1]
        # 下限無條件進位、上限無條件捨去，照提示範圍輸入一定落在有效區間內
        nd = 4 if code == "V" else 2
        lo_s = math.ceil(f(lo) * 10 ** nd) / 10 ** nd
        hi_s = math.floor(f(hi) * 10 ** nd) / 10 ** nd
        return None, (f"DB={db_c:.2f}°C 時，{param} 須介於 {lo_s:.{nd}f} ～ "
                      f"{hi_s:.{nd}f} {unit}（RH 0%～100%）。")
    # 用二分法反算 RH：固定 DB 時 WB、h、v 都隨 RH 單調增加。
    # 不直接呼叫 HAPropsSI("R", ..., code, x)，因為輸入剛好在飽和線上
    # （例如 WB = DB）時，CoolProp 會算出 RH 略大於 1 而報錯。
    r_lo, r_hi = 0.0, 1.0
    try:
        for _ in range(40):
            r_mid = (r_lo + r_hi) / 2.0
            if HAPropsSI(out_name, "T", T, "P", P_ATM, "R", r_mid) < x:
                r_lo = r_mid
            else:
                r_hi = r_mid
    except Exception as e:  # 極端邊界仍可能失敗，不讓整個頁面當掉
        return None, f"無法由此組合計算狀態（{e}）。"
    return (r_lo + r_hi) / 2.0 * 100.0, None


# 濕球線與等焓線幾乎平行，交點對輸入極度敏感，無法可靠定位，直接擋下
BLOCKED_PAIRS = [{"濕球溫度 WB", "焓值 h"}]


def _prop_at(db_c: float, rh_pct: float, param: str) -> float:
    """在 (DB, RH) 狀態下，取出某個條件的值（單位同介面）"""
    code = PARAMS[param][0]
    if code == "T":
        return db_c
    if code == "R":
        return rh_pct
    T, R = db_c + 273.15, rh_pct / 100.0
    if code == "B":
        return HAPropsSI("Twb", "T", T, "P", P_ATM, "R", R) - 273.15
    if code == "H":
        return HAPropsSI("H", "T", T, "P", P_ATM, "R", R) / 1000.0
    return HAPropsSI("V", "T", T, "P", P_ATM, "R", R)


@st.cache_data
def solve_state(p1: str, v1: float, p2: str, v2: float):
    """由任意兩個已知條件求 (DB, RH)。回傳 (db, rh, 錯誤訊息)。
    有乾球：直接用 solve_rh 反算 RH。
    沒有乾球：在 0–50°C 每 0.5°C 掃描，用條件 1 求出各溫度的 RH，
    找條件 2 的誤差變號處再二分逼近；掃描法不需要事先知道函數是否單調。"""
    if {p1, p2} in BLOCKED_PAIRS:
        return None, None, ("濕球溫度＋焓值：兩組線幾乎平行，無法定位狀態點，請換一個條件。")
    if PARAMS[p2][0] == "T":          # 讓乾球固定在第一位，後面只需處理一種情況
        p1, v1, p2, v2 = p2, v2, p1, v1
    if PARAMS[p1][0] == "T":
        rh, err = solve_rh(v1, p2, v2)
        return (v1 if rh is not None else None), rh, err

    def f(db):
        rh, err = solve_rh(db, p1, v1)
        if rh is None:
            return None, None
        return _prop_at(db, rh, p2) - v2, rh

    grid = np.arange(T_MIN, T_MAX + 0.001, 0.5)
    prev = None
    for db in grid:
        val, rh = f(float(db))
        if val is None:
            prev = None
            continue
        if abs(val) < 1e-9:
            return float(db), rh, None
        if prev is not None and (prev[1] < 0) != (val < 0):
            lo, hi, f_lo = prev[0], float(db), prev[1]
            for _ in range(40):
                mid = (lo + hi) / 2.0
                fm, _ = f(mid)
                if fm is None:
                    break
                if (fm < 0) == (f_lo < 0):
                    lo, f_lo = mid, fm
                else:
                    hi = mid
            db_s = (lo + hi) / 2.0
            rh_s = solve_rh(db_s, p1, v1)[0]
            if rh_s is not None:
                return db_s, rh_s, None
        prev = (float(db), val)
    u1, u2 = PARAMS[p1][1], PARAMS[p2][1]
    return None, None, (f"{p1} = {v1:g} {u1} 與 {p2} = {v2:g} {u2} 在乾球 0–50°C、"
                        f"RH 0–100% 範圍內沒有交點，請調整數值。")


@st.cache_data
def sat_w_g(T_c: float) -> float:
    """飽和濕度比 (g/kg) at given 乾球溫度"""
    return HAPropsSI("W", "T", T_c + 273.15, "P", P_ATM, "R", 1.0) * 1000.0


@st.cache_data
def rh_curve(rh_pct: float, n=100):
    Ts = np.linspace(T_MIN, T_MAX, n)
    Ws = []
    for t in Ts:
        try:
            w = HAPropsSI("W", "T", t + 273.15, "P", P_ATM, "R", rh_pct / 100.0) * 1000.0
        except ValueError:
            w = np.nan
        Ws.append(w)
    Ws = np.array(Ws)
    mask = (~np.isnan(Ws)) & (Ws <= W_MAX)
    return Ts[mask], Ws[mask]


@st.cache_data
def wb_line(wb_c: float, n=40):
    """等濕球溫度線：T_db 從 wb_c(飽和點) 到 T_MAX"""
    Ts = np.linspace(wb_c, T_MAX, n)
    Ws = []
    for t in Ts:
        try:
            w = HAPropsSI("W", "Twb", wb_c + 273.15, "T", t + 273.15, "P", P_ATM) * 1000.0
        except ValueError:
            w = np.nan
        Ws.append(w)
    Ws = np.array(Ws)
    mask = (~np.isnan(Ws)) & (Ws <= W_MAX) & (Ws >= 0)
    return Ts[mask], Ws[mask]


def w_for_h(T_c, h_kjkg):
    """等焓線封閉解（標準 ASHRAE 近似公式，避免大量 CoolProp 呼叫）"""
    return (h_kjkg - 1.006 * T_c) / (2501.0 + 1.805 * T_c) * 1000.0


def sat_w_g_vec(Ts):
    return np.array([sat_w_g(round(float(t), 1)) for t in Ts])


def h_line(h_kjkg: float, n=60):
    Ts = np.linspace(T_MIN, T_MAX, n)
    Ws = w_for_h(Ts, h_kjkg)
    mask = (Ws >= 0) & (Ws <= W_MAX) & (Ws <= sat_w_g_vec(Ts) + 0.3)
    return Ts[mask], Ws[mask]


@st.cache_data
def dew_point_T(w_target: float) -> float:
    """飽和曲線反函數：給定濕度比，反推該濕度下的飽和(露點)溫度。
    用於將背景骨架線裁切成貼合飽和曲線的梯形外觀。"""
    if w_target <= sat_w_g(T_MIN):
        return T_MIN
    lo, hi = T_MIN, T_MAX
    for _ in range(25):
        mid = (lo + hi) / 2.0
        if sat_w_g(round(mid, 2)) < w_target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def w_for_v(T_c, v_target):
    """等比容線封閉解（理想氣體近似，與原程式 specific_volume 公式互逆）"""
    T_K = T_c + 273.15
    return (v_target * P_KPA / (R_DA * T_K) - 1.0) / 1.6078 * 1000.0


def v_line(v_target: float, n=60):
    Ts = np.linspace(T_MIN, T_MAX, n)
    Ws = w_for_v(Ts, v_target)
    mask = (Ws >= 0) & (Ws <= W_MAX) & (Ws <= sat_w_g_vec(Ts) + 0.3)
    return Ts[mask], Ws[mask]


# ============================================================
# 繪製空氣線圖（直角座標）
# ============================================================
def draw_chart(db, rh, state, show_h=True, show_v=True, show_wb=True):
    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=110)

    # --- 背景骨架格線：貼合飽和曲線裁切，呈現梯形外觀 ---
    for t in range(0, 51, 5):
        w_top = min(W_MAX, sat_w_g(float(t)))
        if w_top <= 0:
            continue
        lw = 0.8 if t % 10 == 0 else 0.4
        ax.plot([t, t], [0, w_top], color="#d5d5d5", linewidth=lw, zorder=0)
    for wv in range(0, 31, 2):
        t_left = dew_point_T(float(wv))
        lw = 0.8 if wv % 10 == 0 else 0.4
        ax.plot([t_left, 50], [wv, wv], color="#d5d5d5", linewidth=lw, zorder=0)

    # --- 相對濕度曲線 ---
    rh_levels = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    for level in rh_levels:
        Ts, Ws = rh_curve(level)
        is_sat = level == 100
        ax.plot(Ts, Ws,
                 linestyle="-" if is_sat else "--",
                 color="#2c3e50" if is_sat else "#95a5a6",
                 alpha=0.9 if is_sat else 0.55,
                 linewidth=1.5 if is_sat else 0.8, zorder=2)
        if len(Ts) > 3:
            # 各 RH 線標籤沿線分散在不同位置，避免在飽和曲線附近全部擠成一團
            frac = 0.45 + 0.42 * (level / 100.0)
            idx = min(int(len(Ts) * frac), len(Ts) - 1)
            ax.text(Ts[idx], Ws[idx], f" {level}%", fontsize=7, color="#7f8c8d", va="center", zorder=3)

    # --- 等焓線：畫在有效區內（飽和曲線以下），並在貼近飽和曲線的端點直接標數字 ---
    if show_h:
        for hv in range(10, 121, 10):
            Ts, Ws = h_line(float(hv))
            if len(Ts) < 2:
                continue
            ax.plot(Ts, Ws, color="#e67e22", linewidth=0.8, alpha=0.65, zorder=1)

            # 端點在飽和曲線附近（線的起點，T 較低那端）→ 沿線方向外推一小段放標籤
            dx, dy = Ts[0] - Ts[1], Ws[0] - Ws[1]
            norm = max((dx**2 + dy**2) ** 0.5, 1e-6)
            lx = Ts[0] + dx / norm * 1.3
            ly = Ws[0] + dy / norm * 1.3
            ax.text(lx, ly, f"{hv}", fontsize=6.5, color="#c0620a",
                     fontweight="bold", ha="center", va="center", zorder=4,
                     bbox=dict(boxstyle="round,pad=0.1", facecolor="white",
                                edgecolor="none", alpha=0.7))
        # 圖例外加一行說明焓值單位
        ax.text(0.99, 1.045, "等焓線標籤：kJ/kg 乾空氣", transform=ax.transAxes,
                 fontsize=7.5, color="#c0620a", ha="right", va="bottom")

    # --- 等比容線 ---
    if show_v:
        for vv in np.arange(0.78, 0.97, 0.02):
            Ts, Ws = v_line(float(vv))
            if len(Ts) < 2:
                continue
            ax.plot(Ts, Ws, color="#8e44ad", linewidth=0.6, alpha=0.4, zorder=1)

    # --- 等濕球溫度線 ---
    if show_wb:
        for wbv in range(0, 36, 5):
            Ts, Ws = wb_line(float(wbv))
            if len(Ts) < 2:
                continue
            ax.plot(Ts, Ws, color="#2980b9", linewidth=0.5, alpha=0.4, zorder=1)

    # --- 狀態點與查表輔助線 ---
    w = state["W"]
    wb = state["WB"]
    h = state["H"]

    ax.plot(db, w, "o", color="#e74c3c", markersize=8, zorder=6, label="狀態點 P")
    ax.plot([db, db], [0, w], "r--", linewidth=1.5, label="① 乾球溫度 DB", zorder=5)
    ax.plot([db, 50], [w, w], "g--", linewidth=1.5, label="② 濕度比 W", zorder=5)

    w_sat_wb = sat_w_g(round(wb, 1))
    ax.plot([db, wb], [w, w_sat_wb], "b-.", linewidth=1.5, label="③ 濕球溫度 WB", zorder=5)

    ax.annotate(
        f" P ({db:.1f}°C, {rh:.0f}%)\n W={w:.2f} g/kg\n h={h:.1f} kJ/kg",
        xy=(db, w), xytext=(max(db - 16, 1), min(w + 3, 27)),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff9c4", alpha=0.9),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
        fontsize=9, zorder=7,
    )

    ax.set_xlim(0, T_MAX)
    ax.set_ylim(0, W_MAX)
    ax.set_xticks(list(range(0, 51, 10)))
    ax.set_xticklabels([str(t) for t in range(0, 51, 10)])
    ax.set_xlabel("乾球溫度 Dry-Bulb Temperature, DB (°C)", fontsize=10, fontweight="bold")
    ax.set_ylabel("濕度比 Humidity Ratio, W (g/kg 乾空氣)", fontsize=10, fontweight="bold")
    ax.set_title("空氣線圖（直角座標，簡明版）", fontsize=13, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    return fig


# ============================================================
# 完整版：ASHRAE 版面（斜座標）
# 原理：ASHRAE 空氣線圖以「焓 h」與「濕度比 W」為斜交座標，
# 等焓線為平行直線，乾球線則微呈扇形（以 25°C 為垂直基準）。
# 此處以 h 與 W 換算出平面座標 x，再用 matplotlib 直角畫布繪製。
# ============================================================
SKEW_TREF = 25.0                                  # 此溫度的乾球線畫成垂直
SKEW_C = (2501.0 + 1.805 * SKEW_TREF) / 1000.0    # 斜交係數


def h_closed(T_c, w_g):
    """焓封閉式（與 w_for_h 互逆，確保等焓線在斜座標上是直線）"""
    return 1.006 * T_c + w_g / 1000.0 * (2501.0 + 1.805 * T_c)


def skew_xy(T_c, w_g):
    """(乾球溫度, 濕度比) → 斜座標平面 (x, y)；W=0 時 x 恰等於乾球溫度"""
    T_c = np.asarray(T_c, dtype=float)
    w_g = np.asarray(w_g, dtype=float)
    return (h_closed(T_c, w_g) - SKEW_C * w_g) / 1.006, w_g


def sat_T_for_h(h_kjkg: float) -> float:
    """等焓線與飽和曲線的交點溫度（二分法）"""
    lo, hi = T_MIN - 10.0, T_MAX
    for _ in range(30):
        mid = (lo + hi) / 2.0
        if h_closed(mid, sat_w_g(round(mid, 2))) < h_kjkg:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def w_for_wb(T_c, wb_c):
    """等濕球線封閉式（ASHRAE 公式），避免 33 條線大量呼叫 CoolProp 造成卡頓"""
    ws = sat_w_g(round(float(wb_c), 2)) / 1000.0
    w = ((2501.0 - 2.326 * wb_c) * ws - 1.006 * (T_c - wb_c)) / (2501.0 + 1.86 * T_c - 4.186 * wb_c)
    return w * 1000.0


@st.cache_data
def sat_curve_exact(t_top: float, step=0.1):
    """飽和曲線（完整版用）：溫度不做四捨五入，直接以精確溫度計算。
    sat_w_g_vec 會把溫度捨入到 0.1°C，取樣間隔 0.25 時造成 ±0.09 g/kg 鋸齒，
    完整版線條較粗且無其他線遮蔽，鋸齒會被看成曲線扭曲。"""
    Ts = np.append(np.arange(T_MIN, t_top, step), t_top)
    Ws = np.array([HAPropsSI("W", "T", t + 273.15, "P", P_ATM, "R", 1.0) * 1000.0 for t in Ts])
    return Ts, Ws


def draw_chart_full(db, rh, state, show_h=True, show_v=True, show_wb=True):
    fig, ax = plt.subplots(figsize=(10, 7.6), dpi=110)
    # 先固定版面與座標範圍，後面計算文字旋轉角度、刻度尺外推長度才準確
    fig.subplots_adjust(left=0.07, right=0.92, bottom=0.09, top=0.92)
    ax.set_xlim(-9.0, 53.0)
    ax.set_ylim(0.0, W_MAX)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    C_GRID, C_RH, C_H, C_WB, C_V, C_INK = "#b9b9b9", "#5f5e5a", "#c0620a", "#2980b9", "#7f77dd", "#222222"

    def P(T, W, **kw):
        x, y = skew_xy(T, W)
        return ax.plot(x, y, **kw)

    def angle_of(T1, W1, T2, W2):
        """資料座標兩點 → 畫面上的角度（度），讓標籤沿線旋轉"""
        p1 = ax.transData.transform(np.column_stack(skew_xy(T1, W1)))[0]
        p2 = ax.transData.transform(np.column_stack(skew_xy(T2, W2)))[0]
        return np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))

    T_top = dew_point_T(W_MAX)   # 飽和曲線碰到 W=30 上緣的溫度

    # --- 背景格線：乾球每 1°C、濕度比每 1 g/kg，每 5 加粗（同原圖密度）---
    for t in range(0, 51):
        w_top = min(W_MAX, sat_w_g(float(t)))
        P([t, t], [0, w_top], color=C_GRID, linewidth=0.8 if t % 5 == 0 else 0.3, zorder=0)
    for wv in range(0, 31):
        P([dew_point_T(float(wv)), 50], [wv, wv], color=C_GRID,
          linewidth=0.8 if wv % 5 == 0 else 0.3, zorder=0)

    # --- 外框：底邊、右邊（50°C 乾球線）、上緣、飽和曲線 ---
    P([0, 50], [0, 0], color=C_INK, linewidth=1.2, zorder=3)
    P([50, 50], [0, W_MAX], color=C_INK, linewidth=1.2, zorder=3)
    P([T_top, 50], [W_MAX, W_MAX], color=C_INK, linewidth=1.2, zorder=3)
    Ts_sat, Ws_sat = sat_curve_exact(round(T_top, 3))
    P(Ts_sat, Ws_sat, color=C_INK, linewidth=1.8, zorder=3)
    ax.text(*skew_xy(4.0, sat_w_g(4.0) + 3.2), "飽和溫度 °C",
            rotation=angle_of(2, sat_w_g(2.0), 8, sat_w_g(8.0)), fontsize=8, color=C_INK,
            ha="center", va="center")
    for t in range(5, 31, 5):
        x, y = skew_xy(t, sat_w_g(float(t)))
        ax.text(x + 0.5, y - 0.6, f"{t}", fontsize=8, color=C_INK, ha="left", va="top", zorder=4)

    # --- 相對濕度曲線 10%–90%（實線，標籤沿線旋轉）---
    for level in range(10, 100, 10):
        Ts, Ws = rh_curve(level)
        if len(Ts) < 2:
            continue
        P(Ts, Ws, color=C_RH, linewidth=0.8, alpha=0.85, zorder=2)
        # 標籤位置隨 RH 往左移，讓高 RH 的標籤也落在 W<30 的區域內
        t_lab = 46.0 - level * 0.25
        w_lab = HAPropsSI("W", "T", t_lab + 273.15, "P", P_ATM, "R", level / 100.0) * 1000.0
        if w_lab < W_MAX - 1:
            w2 = HAPropsSI("W", "T", t_lab + 274.15, "P", P_ATM, "R", level / 100.0) * 1000.0
            ax.text(*skew_xy(t_lab, w_lab), f"{level}%", fontsize=7.5, color=C_RH,
                    rotation=angle_of(t_lab, w_lab, t_lab + 1, w2), ha="center", va="bottom",
                    zorder=4, bbox=dict(boxstyle="round,pad=0.05", facecolor="white",
                                         edgecolor="none", alpha=0.8))

    # --- 等比容線 0.78–0.94（每 0.01 一條、每 0.02 標數字）---
    if show_v:
        for k in range(78, 95):
            vv = k / 100.0
            Ts = np.arange(T_MIN, T_MAX + 0.01, 0.25)
            Ws = w_for_v(Ts, vv)
            mask = (Ws >= 0) & (Ws <= W_MAX) & (Ws <= sat_w_g_vec(Ts))
            if mask.sum() < 2:
                continue
            P(Ts[mask], Ws[mask], color=C_V, linewidth=0.7, alpha=0.75, zorder=1)
            if k % 2 == 0:
                # 比容線隨溫度上升而 W 下降，最後一點才是貼近底邊（W≈0）那端
                t0 = Ts[mask][-1]
                if w_for_v(t0, vv) < 1.0:
                    t1 = t0 + 0.05
                    ax.text(*skew_xy(t0 - 0.9, 1.6), f"{vv:.2f}", fontsize=7, color=C_V,
                            rotation=angle_of(t0, w_for_v(t0, vv), t1, w_for_v(t1, vv)),
                            ha="center", va="center", zorder=4)
        ax.text(*skew_xy(47.0, 0.6), "比容 m³/kg 乾空氣", fontsize=7.5, color=C_V,
                ha="right", va="bottom")

    # --- 等濕球溫度線（每 1°C，虛線）---
    if show_wb:
        for wbv in range(0, 33):
            Ts = np.linspace(wbv, T_MAX, 50)
            Ws = np.array([w_for_wb(t, wbv) for t in Ts])
            mask = (Ws >= 0) & (Ws <= W_MAX)
            if mask.sum() < 2:
                continue
            P(Ts[mask], Ws[mask], color=C_WB, linewidth=0.6, linestyle=(0, (4, 3)),
              alpha=0.8, zorder=1)

    # --- 等焓線（每 5 kJ/kg 穿過全圖）＋飽和曲線外側的焓值刻度尺 ---
    if show_h:
        # 刻度尺外推長度：以畫面像素計，避免受 x/y 比例影響
        L_PX = 26.0
        scale_pts = []
        for hv in range(10, 126):
            t_s = sat_T_for_h(float(hv))
            on_sat = sat_w_g(round(t_s, 2)) <= W_MAX
            t1 = t_s if on_sat else (hv - 2.501 * W_MAX) / (1.006 + 0.001805 * W_MAX)
            w1 = w_for_h(t1, hv)
            if hv % 5 == 0:
                t_end = min(T_MAX, hv / 1.006)
                P([t1, t_end], [w1, max(0.0, w_for_h(t_end, hv))], color=C_H,
                  linewidth=0.9 if hv % 10 == 0 else 0.6, alpha=0.8, zorder=1)
            if on_sat and hv <= 108:
                # 沿等焓線往飽和區外延伸（畫面座標計算）
                p1 = ax.transData.transform(np.column_stack(skew_xy(t1, w1)))[0]
                p2 = ax.transData.transform(np.column_stack(skew_xy(t1 - 1.0, w_for_h(t1 - 1.0, hv))))[0]
                d = (p2 - p1) / np.hypot(*(p2 - p1))
                start = 0.0 if hv % 5 == 0 else L_PX - 5.0
                inv = ax.transData.inverted()
                a = inv.transform(p1 + d * start)
                b = inv.transform(p1 + d * L_PX)
                ax.plot([a[0], b[0]], [a[1], b[1]], color=C_H, linewidth=0.6,
                        clip_on=False, zorder=2)
                scale_pts.append(b)
                if hv % 10 == 0:
                    c = inv.transform(p1 + d * (L_PX + 12))
                    ax.text(c[0], c[1], f"{hv}", fontsize=8, color=C_H, fontweight="bold",
                            ha="center", va="center", clip_on=False)
        if scale_pts:
            sp_arr = np.array(scale_pts)
            ax.plot(sp_arr[:, 0], sp_arr[:, 1], color=C_H, linewidth=1.1, clip_on=False, zorder=2)
            mid = len(sp_arr) // 2
            pa = ax.transData.transform(sp_arr[mid - 3])
            pb = ax.transData.transform(sp_arr[mid + 3])
            rot = np.degrees(np.arctan2(pb[1] - pa[1], pb[0] - pa[0]))
            off = ax.transData.inverted().transform(
                ax.transData.transform(sp_arr[mid]) + np.array([-30.0, 30.0]))
            ax.text(off[0], off[1], "焓 h, kJ/kg 乾空氣", fontsize=9, color=C_H,
                    rotation=rot, ha="center", va="center", clip_on=False)

    # --- 座標刻度：乾球在底邊、濕度比在右邊（同 ASHRAE）---
    for t in range(0, 51, 5):
        ax.text(t, -0.55, f"{t}", fontsize=9, ha="center", va="top", clip_on=False)
    for wv in range(0, 31, 2):
        x, _ = skew_xy(50.0, float(wv))
        ax.text(x + 0.6, wv, f"{wv}", fontsize=9, ha="left", va="center", clip_on=False)
    ax.text(25, -2.0, "乾球溫度 Dry-Bulb Temperature, DB (°C)", fontsize=10,
            fontweight="bold", ha="center", va="top", clip_on=False)
    ax.text(skew_xy(50.0, 15.0)[0] + 3.2, 15.0, "濕度比 Humidity Ratio, W (g/kg 乾空氣)",
            fontsize=10, fontweight="bold", rotation=90, ha="center", va="center", clip_on=False)
    ax.text(-8.5, 29.5, "海平面　標準大氣壓 101.325 kPa\n乾球溫度 0–50 °C",
            fontsize=8.5, color=C_INK, ha="left", va="top")

    # --- 狀態點與查表輔助線（紅色疊加）---
    w = state["W"]
    wb = state["WB"]
    h = state["H"]
    Px, Py = skew_xy(db, w)
    ax.plot(Px, Py, "o", color="#e74c3c", markersize=8, zorder=8, label="狀態點 P")
    P([db, db], [0, w], color="red", linestyle="--", linewidth=1.5, zorder=7, label="① 乾球溫度 DB")
    P([db, 50], [w, w], color="green", linestyle="--", linewidth=1.5, zorder=7, label="② 濕度比 W")
    Ts_wb = np.linspace(wb, db, 20)
    P(Ts_wb, [w_for_wb(t, wb) for t in Ts_wb], color="blue", linestyle="-.", linewidth=1.5,
      zorder=7, label="③ 濕球溫度 WB")
    # ④ 焓：沿通過 P 的等焓線延伸到刻度尺（用封閉式焓值，保證與等焓線平行）
    h_p = float(h_closed(db, w))
    t_s = sat_T_for_h(h_p)
    p1 = ax.transData.transform(np.column_stack(skew_xy(t_s, w_for_h(t_s, h_p))))[0]
    p2 = ax.transData.transform(np.column_stack(skew_xy(t_s - 1.0, w_for_h(t_s - 1.0, h_p))))[0]
    d = (p2 - p1) / np.hypot(*(p2 - p1))
    end = ax.transData.inverted().transform(p1 + d * 26.0)
    ax.plot([Px, end[0]], [Py, end[1]], color="#e67e22", linestyle=":", linewidth=1.8,
            zorder=7, clip_on=False, label="④ 焓值 h")

    ax.annotate(
        f" P ({db:.1f}°C, {rh:.0f}%)\n W={w:.2f} g/kg\n h={h:.1f} kJ/kg",
        xy=(Px, Py), xytext=(min(Px + 4, 38), max(Py - 7, 2)),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff9c4", alpha=0.95),
        arrowprops=dict(arrowstyle="->"), fontsize=9, zorder=9,
    )
    ax.set_title("空氣線圖（斜座標・完整版）", fontsize=13, fontweight="bold", pad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.42), fontsize=8, framealpha=0.95)
    return fig


# ============================================================
# 圖解查表步驟（主圖下方可展開區塊）
# 依使用者選的兩個條件自動產生步驟：條件 1 → 條件 2 → 交點 P
# → 換算沒有輸入的 DB／RH → 其餘看文字教學。
# 放大圖以 P 為中心；說明文字放在圖下方，不蓋住線條。
# ============================================================
ILL_COLOR = {
    "乾球溫度 DB": "#E24B4A", "相對濕度 RH": "#BA7517", "濕球溫度 WB": "#185FA5",
    "焓值 h": "#2E8B57", "比容 v": "#7F77DD", "P": "#E24B4A", "gray": "#5F5E5A",
}


def _sat_exact(T_c: float) -> float:
    """飽和濕度比（精確溫度，不捨入；放大圖範圍小，捨入誤差會看得出來）"""
    return HAPropsSI("W", "T", T_c + 273.15, "P", P_ATM, "R", 1.0) * 1000.0


def _bisect(f, lo, hi, n=40):
    """f(lo)、f(hi) 異號時二分求根"""
    f_lo = f(lo)
    for _ in range(n):
        mid = (lo + hi) / 2.0
        if (f(mid) < 0) == (f_lo < 0):
            lo, f_lo = mid, f(mid)
        else:
            hi = mid
    return (lo + hi) / 2.0


def build_ill_steps(p1, p2, db, rh, state):
    """產生圖解步驟清單：每步 = dict(text, layer, badge)。
    layer 為畫圖用的代號，badge 為步驟編號圓圈放的位置 (T, W)。
    畫線用的 WB、h、v 以「通過 P 的封閉式」反推，保證線一定穿過 P；
    文字顯示的數值仍用 CoolProp 結果（與右側一致）。"""
    W = state["W"]
    g = {}
    # 讓線穿過 P 的等效值
    g["wb"] = _bisect(lambda b: w_for_wb(db, b) - W, -10.0, db)
    g["h"] = 1.006 * db + W / 1000.0 * (2501.0 + 1.805 * db)
    g["v"] = R_DA * (db + 273.15) * (1.0 + 1.6078 * W / 1000.0) / P_KPA
    g["t_h"] = _bisect(lambda t: w_for_h(t, g["h"]) - _sat_exact(t), -10.0, 60.0)   # 焓線碰飽和曲線
    g["t_v0"] = g["v"] * P_KPA / R_DA - 273.15                                       # 比容線碰底邊 W=0
    g["t_vs"] = _bisect(lambda t: w_for_v(t, g["v"]) - _sat_exact(t), -10.0, 60.0)  # 比容線碰飽和曲線

    WB, H, V = state["WB"], state["H"], state["V"]
    sub = {
        "乾球溫度 DB": [dict(text=f"在橫軸找到乾球溫度 DB = {db:.1f}°C，往上畫垂直線（紅色虛線）。",
                         layer="DB", badge=(db, None))],
        "相對濕度 RH": [dict(text=(f"找到相對濕度 RH = {rh:.0f}% 的弧線（褐色）。RH 弧線由左下往右上彎，"
                               f"越靠近飽和曲線 RH 越大；介於兩條弧線之間要內插。"),
                         layer="RH", badge=None)],
        "濕球溫度 WB": [dict(text=(f"在飽和曲線上找到 {WB:.1f}°C。飽和曲線上 RH = 100%，濕球溫度等於乾球溫度，"
                               f"所以每條濕球線都從飽和曲線上同溫度的位置出發。"),
                         layer="WB0", badge=(g["wb"], _sat_exact(g["wb"]))),
                    dict(text=f"沿藍色虛線（WB {WB:.1f}°C 等濕球線）往右下，線上每一點的濕球溫度都是 {WB:.1f}°C。",
                         layer="WB", badge=None)],
        "焓值 h": [dict(text=(f"在飽和曲線外側的焓刻度尺找到 h = {H:.1f} kJ/kg"
                           f"（放大圖以這條焓線碰到飽和曲線的位置表示）。"),
                    layer="H0", badge=(g["t_h"], _sat_exact(g["t_h"]))),
                 dict(text=f"沿綠色斜線（等焓線，與刻度尺上的焓線平行）往右下，線上每一點的焓值都是 {H:.1f} kJ/kg。",
                    layer="H", badge=None)],
        "比容 v": [dict(text=(f"在圖下方找到比容 v = {V:.4f} m³/kg 的位置"
                           f"（比容線每 0.01 一條，介於兩條之間要內插）。"),
                    layer="V0", badge=(g["t_v0"], 0.0)),
                 dict(text=f"沿紫色陡斜線往左上，線上每一點的比容都是 {V:.4f} m³/kg。",
                    layer="V", badge=None)],
    }
    steps = []
    for p in (p1, p2):
        steps += sub[p]
    steps.append(dict(text=f"兩條線的交點就是狀態點 P。", layer="P", badge=None))
    given = {p1, p2}
    if "乾球溫度 DB" not in given:
        steps.append(dict(text=f"讀乾球溫度：從 P 往下對到橫軸，DB ≈ {db:.1f}°C。",
                          layer="DBR", badge=None))
    if "相對濕度 RH" not in given:
        lo10 = int(rh // 10) * 10
        if abs(rh - round(rh / 10) * 10) < 0.5:
            where = f"P 落在 {round(rh / 10) * 10:.0f}% 弧線上"
        else:
            where = f"P 落在 {lo10}% 與 {lo10 + 10}% 弧線之間"
        steps.append(dict(text=f"讀相對濕度：{where}，內插得 RH ≈ {rh:.0f}%（圖中褐色線）。",
                          layer="RHR", badge=None))
    steps.append(dict(text="其餘數值（W、h、v、DP）照右側文字教學的步驟二～五讀取。",
                      layer="END", badge=None))
    return steps, g


def draw_ill_fig(p1, p2, db, rh, state, steps, g, k):
    """畫放大圖：顯示第 1～k 步的標示（累積），並在第 k 步位置畫編號圓圈"""
    W = state["W"]
    given = {p1, p2}
    # --- 視窗範圍：P 與各條件起點都要看得到 ---
    xs, ys = [db], [W]
    if "濕球溫度 WB" in given:
        xs.append(g["wb"]); ys.append(_sat_exact(g["wb"]))
    if "焓值 h" in given:
        xs.append(g["t_h"]); ys.append(_sat_exact(g["t_h"]))
    if "比容 v" in given:
        xs += [g["t_v0"], g["t_vs"]]; ys.append(_sat_exact(g["t_vs"]))
    x0, x1 = max(T_MIN, min(xs) - 3.0), min(T_MAX, max(xs) + 6.0)
    if x1 - x0 < 16:   # 至少 16°C 寬，避免畫面太擠
        x1 = min(T_MAX, x0 + 16)
        x0 = max(T_MIN, x1 - 16)
    # 上緣至少要包含「乾球垂直線碰到飽和曲線」的高度，乾球線與飽和曲線才不會被切掉
    ys.append(_sat_exact(db))
    y1 = min(W_MAX, max(5.0, max(ys) * 1.08 + 1.0))

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=110)
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, y1)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_xlabel("乾球溫度 DB (°C)")
    ax.set_ylabel("濕度比 W (g/kg)")
    ax.grid(True, color="#dddddd", linewidth=0.5)
    # 四邊加框：放大圖的線條在框線處截止，看起來是刻意的視窗邊界
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#888888")
        sp.set_linewidth(0.8)
    Ts = np.linspace(x0, x1, 120)
    sat = np.array([_sat_exact(t) for t in Ts])
    # 飽和曲線左側塗白，讓背景線只出現在曲線右下
    ax.fill_between(Ts, sat, y1 + 1, color="white", zorder=2)
    # --- 背景線族（淡色）---
    for lv in range(10, 100, 10):
        rt, rw = rh_curve(float(lv))
        ax.plot(rt, rw, color="#888780", linewidth=0.6, alpha=0.5, zorder=1)
        t_lab = x1 - 0.8
        w_lab = np.interp(t_lab, rt, rw) if len(rt) else 99
        if w_lab < y1 * 0.95:
            ax.text(t_lab, w_lab, f"{lv}%", fontsize=7, color="#888780", ha="right", va="bottom")
    for b in range(int(x0) - 10, int(x1) + 1, 2):
        tt = np.linspace(max(b, x0), x1, 40)
        ww = np.array([w_for_wb(t, b) for t in tt])
        m = (ww >= 0) & (ww <= y1)
        ax.plot(tt[m], ww[m], color="#378ADD", linewidth=0.6, alpha=0.35, linestyle=(0, (4, 3)), zorder=1)
    if "焓值 h" in given:
        for hv in range(0, 130, 5):
            ww = w_for_h(Ts, hv)
            m = (ww >= 0) & (ww <= sat)
            ax.plot(Ts[m], ww[m], color="#2E8B57", linewidth=0.6, alpha=0.35, zorder=1)
    if "比容 v" in given:
        for kv in range(75, 97):
            ww = w_for_v(Ts, kv / 100.0)
            m = (ww >= 0) & (ww <= sat)
            ax.plot(Ts[m], ww[m], color="#7F77DD", linewidth=0.6, alpha=0.4, zorder=1)
    ax.plot(Ts, sat, color="#222222", linewidth=2.4, zorder=3)
    for t in range(int(np.ceil(x0)), int(x1) + 1):
        # 太靠左邊界的刻度會跑出圖外，略過
        if t % 5 == 0 and _sat_exact(t) < y1 * 0.97 and t - x0 > 1.0:
            ax.text(t - 0.3, _sat_exact(t) + 0.2, f"{t}", fontsize=8, color="#444444", ha="right", zorder=4)

    # --- 各步驟標示（累積畫到第 k 步）---
    def badge(n, T, Wv, color, dx=0.0, dy=0.0):
        ax.text(T + dx, Wv + dy, str(n), fontsize=10, color="white", fontweight="bold", ha="center",
                va="center", zorder=10,
                bbox=dict(boxstyle="circle,pad=0.3", facecolor=color, edgecolor="none"))

    dxu = (x1 - x0) / 30.0   # 編號圓圈偏移量，隨視窗大小調整
    dyu = y1 / 18.0
    for i, st_ in enumerate(steps[:k]):
        lay, n, cur = st_["layer"], i + 1, (i == k - 1)
        if lay == "DB":
            ax.plot([db, db], [0, _sat_exact(db)], color=ILL_COLOR["乾球溫度 DB"], linestyle="--",
                    linewidth=2, zorder=5)
            pos, col, off = (db, y1 * 0.06), ILL_COLOR["乾球溫度 DB"], (dxu * 1.2, 0)
        elif lay == "RH":
            rt, rw = rh_curve(float(rh))
            ax.plot(rt, rw, color=ILL_COLOR["相對濕度 RH"], linewidth=2.2, zorder=5)
            t_b = x0 + (x1 - x0) * 0.25
            t_l = x0 + (x1 - x0) * 0.85
            ax.text(t_l, float(np.interp(t_l, rt, rw)) + dyu * 0.3, f"RH {rh:.0f}%", fontsize=9,
                    color=ILL_COLOR["相對濕度 RH"], fontweight="bold", ha="center", zorder=7)
            pos, col, off = (t_b, float(np.interp(t_b, rt, rw))), ILL_COLOR["相對濕度 RH"], (0, dyu)
        elif lay == "WB0":
            ax.plot(g["wb"], _sat_exact(g["wb"]), "o", markersize=11, markerfacecolor="none",
                    markeredgecolor=ILL_COLOR["濕球溫度 WB"], markeredgewidth=2, zorder=6)
            ax.text(g["wb"] + dxu * 0.6, _sat_exact(g["wb"]) + dyu * 0.3, f"{state['WB']:.1f}°C", fontsize=9,
                    color=ILL_COLOR["濕球溫度 WB"], fontweight="bold", zorder=7)
            pos, col, off = (g["wb"], _sat_exact(g["wb"])), ILL_COLOR["濕球溫度 WB"], (-dxu * 1.3, dyu * 0.4)
        elif lay == "WB":
            tt = np.linspace(g["wb"], x1, 60)
            ww = np.array([w_for_wb(t, g["wb"]) for t in tt])
            m = ww >= 0
            ax.plot(tt[m], ww[m], color=ILL_COLOR["濕球溫度 WB"], linewidth=2.8, linestyle=(0, (7, 4)), zorder=5)
            t_b = g["wb"] + (min(x1, tt[m][-1]) - g["wb"]) * 0.75
            pos, col, off = (t_b, w_for_wb(t_b, g["wb"])), ILL_COLOR["濕球溫度 WB"], (0, dyu)
        elif lay == "H0":
            ax.plot(g["t_h"], _sat_exact(g["t_h"]), "o", markersize=11, markerfacecolor="none",
                    markeredgecolor=ILL_COLOR["焓值 h"], markeredgewidth=2, zorder=6)
            ax.text(g["t_h"] + dxu * 0.6, _sat_exact(g["t_h"]) + dyu * 0.3, f"h {state['H']:.1f}", fontsize=9,
                    color=ILL_COLOR["焓值 h"], fontweight="bold", zorder=7)
            pos, col, off = (g["t_h"], _sat_exact(g["t_h"])), ILL_COLOR["焓值 h"], (-dxu * 1.3, dyu * 0.4)
        elif lay == "H":
            tt = np.linspace(g["t_h"], x1, 60)
            ww = w_for_h(tt, g["h"])
            m = ww >= 0
            ax.plot(tt[m], ww[m], color=ILL_COLOR["焓值 h"], linewidth=2.8, zorder=5)
            t_b = g["t_h"] + (min(x1, tt[m][-1]) - g["t_h"]) * 0.75
            pos, col, off = (t_b, float(w_for_h(t_b, g["h"]))), ILL_COLOR["焓值 h"], (0, dyu)
        elif lay == "V0":
            ax.plot(g["t_v0"], 0, "o", markersize=11, markerfacecolor="none", clip_on=False,
                    markeredgecolor=ILL_COLOR["比容 v"], markeredgewidth=2, zorder=6)
            ax.text(g["t_v0"] - dxu * 0.5, dyu * 0.5, f"v {state['V']:.4f}", fontsize=9, ha="right",
                    color=ILL_COLOR["比容 v"], fontweight="bold", zorder=7)
            pos, col, off = (g["t_v0"], 0.0), ILL_COLOR["比容 v"], (dxu * 1.3, dyu * 0.8)
        elif lay == "V":
            tt = np.linspace(g["t_vs"], g["t_v0"], 60)
            ww = w_for_v(tt, g["v"])
            ax.plot(tt, ww, color=ILL_COLOR["比容 v"], linewidth=2.8, zorder=5)
            t_b = g["t_vs"] + (g["t_v0"] - g["t_vs"]) * 0.35
            pos, col, off = (t_b, float(w_for_v(t_b, g["v"]))), ILL_COLOR["比容 v"], (dxu * 1.3, 0)
        elif lay == "P":
            ax.plot(db, W, "o", color=ILL_COLOR["P"], markersize=10, zorder=8)
            ax.text(db + dxu * 0.6, W - dyu * 0.6, "P", fontsize=13, fontweight="bold",
                    color="#A32D2D", zorder=8)
            pos, col, off = (db, W), ILL_COLOR["P"], (dxu * 1.6, dyu * 0.9)
        elif lay == "DBR":
            ax.plot([db, db], [0, W], color=ILL_COLOR["gray"], linestyle=":", linewidth=1.8, zorder=5)
            ax.text(db, y1 * 0.02, f"{db:.1f}", fontsize=9, color="#A32D2D", ha="center", va="bottom",
                    fontweight="bold", zorder=7, bbox=dict(facecolor="white", edgecolor="none", pad=1))
            pos, col, off = (db, W * 0.5), ILL_COLOR["gray"], (dxu * 1.2, 0)
        elif lay == "RHR":
            # 只畫通過 P 的那一條 RH 弧線（不畫前後兩條 10% 弧線，避免混淆）
            rt, rw = rh_curve(float(rh))
            ax.plot(rt, rw, color=ILL_COLOR["相對濕度 RH"], linewidth=2.2, zorder=5)
            t_l = x0 + (x1 - x0) * 0.12
            w_l = float(np.interp(t_l, rt, rw))
            if w_l < y1 * 0.95:
                ax.text(t_l, w_l + dyu * 0.25, f"RH ≈ {rh:.0f}%", fontsize=9, color=ILL_COLOR["相對濕度 RH"],
                        fontweight="bold", zorder=7)
            pos, col, off = (db, W), ILL_COLOR["相對濕度 RH"], (-dxu * 1.6, dyu * 0.9)
        else:   # END：不加標示
            continue
        if cur:
            badge(n, pos[0] if pos[1] is not None else db, pos[1], col, *off)
    ax.set_title(f"放大圖：{p1} ＋ {p2}", fontsize=11)
    fig.tight_layout()
    return fig


# ============================================================
# UI
# ============================================================
with st.sidebar:
    st.header("輸入參數")
    names = list(PARAMS.keys())
    p1 = st.selectbox("已知條件 1", names, index=0, key="p1")
    c1, u1, lo1, hi1, d1, s1, f1 = PARAMS[p1]
    # 數值框 key 依「位置＋參數」區分：各自記住上次輸入的值
    v1 = st.number_input(f"{p1} ({u1})", min_value=lo1, max_value=hi1, value=d1,
                         step=s1, format=f1, key=f"v1_{c1}")
    names2 = [n for n in names if n != p1]          # 條件 2 不出現條件 1 已選的項目
    default2 = "相對濕度 RH" if "相對濕度 RH" in names2 else names2[0]
    p2 = st.selectbox("已知條件 2", names2, index=names2.index(default2), key=f"p2_{c1}")
    c2, u2, lo2, hi2, d2, s2, f2 = PARAMS[p2]
    v2 = st.number_input(f"{p2} ({u2})", min_value=lo2, max_value=hi2, value=d2,
                         step=s2, format=f2, key=f"v2_{c2}")
    # 確認鍵：改輸入時圖表不動，按「確認」才把目前輸入套用到圖表與結果。
    # 已套用的條件存在 session_state；首次開啟直接套用預設值（乾球 25°C＋RH 50%）
    if "applied" not in st.session_state:
        st.session_state["applied"] = (p1, v1, p2, v2)
    if st.button("✔ 確認", type="primary", width="stretch"):
        st.session_state["applied"] = (p1, v1, p2, v2)
    # 之後的計算、結果與教學說明一律使用「已套用」的條件
    p1, v1, p2, v2 = st.session_state["applied"]
    db, rh, err2 = solve_state(p1, v1, p2, v2)
    if err2:
        # 輸入不合理：顯示提示，圖表與結果保留上一個有效狀態點
        st.error(f"⚠️ {err2}\n\n圖表維持上一個有效的狀態點。")
        db, rh = st.session_state.get("last_valid", (25.0, 50.0))
    else:
        st.session_state["last_valid"] = (db, rh)

    st.markdown("---")
    st.header("圖表顯示設定")
    chart_mode = st.radio("圖表版本", ["簡明版", "完整版"], index=0,
                          help="完整版：斜座標、焓值刻度尺，線密度同原圖")
    is_full = chart_mode != "簡明版"
    # 勾選框依版本分開記憶（key 不同）：完整版預設全開，才有原圖的完整樣貌
    show_h = st.checkbox("顯示等焓線 (h)", value=True, key=f"show_h_{is_full}")
    show_v = st.checkbox("顯示等比容線 (v)", value=is_full, key=f"show_v_{is_full}")
    show_wb = st.checkbox("顯示等濕球溫度線 (WB)", value=is_full, key=f"show_wb_{is_full}")

    st.markdown("---")
    st.caption("標準大氣壓 P = 101.325 kPa")
    if FONT_NAME is None:
        st.warning("⚠️ 目前環境找不到中文字型，圖表中文可能顯示為方框。部署到 Streamlit Cloud 時請加入 packages.txt（見下方說明）。")

state = calc_state(db, rh)

col_chart, col_info = st.columns([1.55, 1])

with col_chart:
    if is_full:
        fig = draw_chart_full(db, rh, state, show_h=show_h, show_v=show_v, show_wb=show_wb)
    else:
        fig = draw_chart(db, rh, state, show_h=show_h, show_v=show_v, show_wb=show_wb)
    st.pyplot(fig, width="stretch")

    # 圖解查表步驟：預設收合；條件改變（按確認）後回到第 1 步
    with st.expander(f"🔍 圖解查表步驟（{p1}＋{p2}）", expanded=False):
        if err2:
            st.info("目前輸入的條件無效，修正後按「確認」再看圖解。")
        else:
            ill_steps, ill_g = build_ill_steps(p1, p2, db, rh, state)
            n_steps = len(ill_steps)
            ill_key = (p1, v1, p2, v2)
            if st.session_state.get("ill_key") != ill_key:
                st.session_state["ill_key"] = ill_key
                st.session_state["ill_k"] = 1

            def _ill_move(d):
                st.session_state["ill_k"] = min(max(st.session_state["ill_k"] + d, 1), n_steps)

            b1, b2, b3 = st.columns([1, 1, 2])
            b1.button("⬅ 上一步", on_click=_ill_move, args=(-1,), width="stretch", key="ill_prev")
            b2.button("下一步 ➡", on_click=_ill_move, args=(1,), width="stretch", key="ill_next")
            k = st.session_state["ill_k"]
            b3.markdown(f"**第 {k} / {n_steps} 步**")
            st.pyplot(draw_ill_fig(p1, p2, db, rh, state, ill_steps, ill_g, k), width="stretch")
            st.info(f"{'①②③④⑤⑥⑦⑧'[k - 1]} {ill_steps[k - 1]['text']}")

with col_info:
    st.subheader("📊 查表與計算結果")
    m1, m2 = st.columns(2)
    m1.metric("濕球溫度 WB", f"{state['WB']:.2f} °C")
    m2.metric("濕度比 W", f"{state['W']:.2f} g/kg")
    m1.metric("焓值 h", f"{state['H']:.2f} kJ/kg")
    m2.metric("比容 v", f"{state['V']:.4f} m³/kg")
    given = {p1, p2}
    extra = [("露點溫度 DP", f"{state['DP']:.2f} °C")]
    if "相對濕度 RH" not in given:
        extra.append(("相對濕度 RH", f"{rh:.2f} %"))
    if "乾球溫度 DB" not in given:
        extra.append(("乾球溫度 DB", f"{db:.2f} °C"))
    if len(extra) == 1:            # 乾球＋相對濕度：與原本畫面相同
        st.metric(*extra[0])
    else:
        for i, (lab, val) in enumerate(extra):
            (m1 if i % 2 == 0 else m2).metric(lab, val)

    st.subheader("📝 一步步查表教學說明")
    # 步驟一依使用者選的兩個條件，說明各自是哪一族線、交點即為 P
    line_desc = {
        "乾球溫度 DB": f"乾球溫度 DB = {db:.1f}°C 的垂直線（橫軸刻度）",
        "相對濕度 RH": f"相對濕度 RH = {rh:.0f}% 弧線",
        "濕球溫度 WB": f"濕球溫度 WB = {state['WB']:.1f}°C 斜線（由飽和曲線上 {state['WB']:.1f}°C 處往右下）",
        "焓值 h": f"焓值 h = {state['H']:.1f} kJ/kg 斜線（由焓刻度尺往右下，與焓線平行）",
        "比容 v": f"比容 v = {state['V']:.4f} m³/kg 陡斜線（在相鄰兩條比容線間內插）",
    }
    if given == {"乾球溫度 DB", "相對濕度 RH"}:
        # 預設組合維持原本的說明文字
        step1 = (f"1. 在橫軸找到乾球溫度 DB = {db:.1f}°C。\n"
                 f"2. 沿垂直線向上延伸，找到與相對濕度 RH = {rh:.0f}% 弧線的交點 P。\n")
    else:
        conv = []
        if "乾球溫度 DB" not in given:
            conv.append(f"DB ≈ {db:.1f}°C")
        if "相對濕度 RH" not in given:
            conv.append(f"RH ≈ {rh:.0f}%")
        step1 = (f"1. 找到{line_desc[p1]}。\n"
                 f"2. 再找到{line_desc[p2]}，兩線交點即為 P（換算 {'、'.join(conv)}）。\n")
    steps_text = f"""
**步驟一：定位狀態點**
{step1}3. 點 P 即為目前空氣狀態點。

**步驟二：讀取濕度比 W**
- 從點 P 向右拉水平線至縱軸。
- 讀出濕度比 W ≈ **{state['W']:.2f} g/kg 乾空氣**。

**步驟三：讀取濕球溫度 WB**
- 從點 P 沿左上方等濕球（等焓）斜線移動，至 100% 飽和曲線的交點。
- 對應溫度即為濕球溫度 WB ≈ **{state['WB']:.2f} °C**。

**步驟四：讀取焓值 h**
- 沿與焓線平行的斜線延伸至圖表外側的焓刻度尺。
- 讀出焓值 h ≈ **{state['H']:.2f} kJ/kg 乾空氣**。

**步驟五：讀取比容 v**
- 觀察穿過點 P 附近的比容線（陡峭斜線族）。
- 比例內插得出比容 v ≈ **{state['V']:.4f} m³/kg 乾空氣**。

**補充：露點溫度 DP**
- 從點 P 向左水平延伸至 100% 飽和曲線，對應溫度即為露點 DP ≈ **{state['DP']:.2f} °C**。
"""
    st.markdown(steps_text)
