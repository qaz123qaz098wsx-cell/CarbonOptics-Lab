#!/usr/bin/env python3
"""
CarbonOptics-Lab：碳质气溶胶多尺度光学仿真与 PAS-CRD 实验规划平台
===================================================================
整合：
  - Tab 1 : 经典均质球 Mie 散射（BHMIE）与光学分区 / MAC 计算
  - Tab 2 : 核-壳透镜增强与棕碳屏蔽效应（Lack & Cappa 2010, ACP Fig. 3 复现）
  - Tab 3 : 双波长 AAE 误判边界与二维交互相图（Lack & Cappa 2010 Fig. 8a / Fig. 9）
  - Tab 4 : PAS-CRD 实验室规划与 AAE 拟合方法学避坑工作台（双波长比值 vs 三波长对数线性回归）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from mie_core import (
    LC2010_K_BRC,
    LC2010_WAV_NM,
    N_SHELL_LC2010,
    bhmie,
    calc_aae_ols,
    calc_aae_pair,
    compute_lc2010_point,
    integrate_lognormal,
    k_brown_lc2010,
    self_test,
)

# ===================== 页面全局配置 =====================
st.set_page_config(
    page_title="CarbonOptics-Lab | 碳质气溶胶光学仿真平台",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 注入专业暗黑科研风 CSS 样式
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2.0rem;
    }
    .kpi-card {
        background: linear-gradient(145deg, #161B22 0%, #11161D 100%);
        border: 1px solid #30363D;
        border-top: 3px solid #FF4B4B;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.32);
    }
    .kpi-card.blue { border-top-color: #58A6FF; }
    .kpi-card.green { border-top-color: #3FB950; }
    .kpi-card.amber { border-top-color: #D29922; }
    .kpi-card.purple { border-top-color: #BC8CFF; }
    .kpi-title {
        color: #8B949E;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-bottom: 4px;
    }
    .kpi-value {
        color: #F0F6FC;
        font-size: 1.55rem;
        font-weight: 700;
        font-family: "JetBrains Mono", "Consolas", monospace;
        line-height: 1.25;
    }
    .kpi-sub {
        color: #9EA7B3;
        font-size: 0.78rem;
        margin-top: 5px;
    }
    .badge-pass {
        display: inline-block;
        background: rgba(63, 185, 80, 0.16);
        color: #3FB950;
        border: 1px solid rgba(63, 185, 80, 0.45);
        border-radius: 999px;
        padding: 3px 11px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-fail {
        display: inline-block;
        background: rgba(255, 75, 75, 0.16);
        color: #FF4B4B;
        border: 1px solid rgba(255, 75, 75, 0.45);
        border-radius: 999px;
        padding: 3px 11px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .diag-ok {
        background: rgba(46, 160, 67, 0.14);
        border: 1px solid rgba(63, 185, 80, 0.55);
        border-left: 5px solid #3FB950;
        border-radius: 8px;
        padding: 14px 18px;
        color: #E6EDF3;
        margin: 8px 0 14px 0;
    }
    .diag-bad {
        background: rgba(248, 81, 73, 0.14);
        border: 1px solid rgba(255, 75, 75, 0.55);
        border-left: 5px solid #FF4B4B;
        border-radius: 8px;
        padding: 14px 18px;
        color: #E6EDF3;
        margin: 8px 0 14px 0;
    }
    .section-note {
        background: #161B22;
        border: 1px solid #30363D;
        border-radius: 8px;
        padding: 10px 14px;
        color: #C9D1D9;
        font-size: 0.86rem;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(title: str, value: str, sub: str, accent: str = "red") -> None:
    cls = f"kpi-card {accent}" if accent in {"blue", "green", "amber", "purple"} else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_dark_plotly_layout(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    """统一设置专业暗黑科研风 Plotly 图表布局。"""
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=15, color="#F0F6FC"), x=0.01),
        paper_bgcolor="#161B22",
        plot_bgcolor="#0E1117",
        height=height,
        margin=dict(l=56, r=52, t=54, b=50),
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", size=12, color="#C9D1D9"),
        legend=dict(
            bgcolor="rgba(22, 27, 34, 0.86)",
            bordercolor="#30363D",
            borderwidth=1,
            font=dict(size=11),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(110, 118, 129, 0.22)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(110, 118, 129, 0.22)", zeroline=False)
    return fig


# ===================== 缓存核心重计算函数 (@st.cache_data) =====================
@st.cache_data(show_spinner=False)
def cached_self_test() -> dict:
    return self_test(verbose=False)


@st.cache_data(show_spinner=False)
def cached_bhmie_size_sweep(
    n_real: float,
    k_imag: float,
    rho_g_cm3: float,
    wav_nm: float,
    d_min_nm: float,
    d_max_nm: float,
    n_points: int = 240,
) -> pd.DataFrame:
    d_arr = np.linspace(d_min_nm, d_max_nm, n_points)
    m_val = complex(n_real, -abs(k_imag))
    rows = []
    for d_nm in d_arr:
        x_val = float(np.pi * d_nm / wav_nm)
        res = bhmie(m_val, x_val)
        mac = (1500.0 * res.Q_abs) / (rho_g_cm3 * d_nm) if (rho_g_cm3 > 0 and d_nm > 0) else 0.0
        rows.append(
            {
                "D_nm": float(d_nm),
                "x": x_val,
                "Q_ext": res.Q_ext,
                "Q_sca": res.Q_sca,
                "Q_abs": res.Q_abs,
                "Q_back": res.Q_back,
                "g": res.g,
                "SSA": res.SSA,
                "MAC_m2_g": mac,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def cached_bhmie_spectral_sweep(
    n_real: float,
    k_imag: float,
    rho_g_cm3: float,
    d_ref_nm: float,
    use_lc2010_dispersion: bool = False,
    wav_min: float = 350.0,
    wav_max: float = 850.0,
    n_wav: int = 101,
) -> pd.DataFrame:
    wav_arr = np.linspace(wav_min, wav_max, n_wav)
    scale_brc = k_imag / float(k_brown_lc2010(400.0)) if use_lc2010_dispersion else 1.0
    rows = []
    for wav in wav_arr:
        k_eff = float(k_brown_lc2010(wav, scale=scale_brc)) if use_lc2010_dispersion else abs(k_imag)
        m_val = complex(n_real, -k_eff)
        x_val = float(np.pi * d_ref_nm / wav)
        res = bhmie(m_val, x_val)
        mac = (1500.0 * res.Q_abs) / (rho_g_cm3 * d_ref_nm)
        rows.append(
            {
                "wavelength_nm": float(wav),
                "k_eff": k_eff,
                "x": x_val,
                "Q_ext": res.Q_ext,
                "Q_sca": res.Q_sca,
                "Q_abs": res.Q_abs,
                "SSA": res.SSA,
                "g": res.g,
                "MAC_m2_g": mac,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def cached_lc2010_spectrum(
    d_core_nm: float,
    d_shell_nm: float,
    n_bc: float,
    k_bc: float,
    k_scale: float,
    gsd: float,
    n_wav: int = 75,
) -> pd.DataFrame:
    wavs = np.linspace(380.0, 750.0, n_wav)
    # 确保 400 nm 精确包含在采样网格中
    if not np.any(np.isclose(wavs, 400.0)):
        wavs = np.sort(np.unique(np.append(wavs, 400.0)))
    m_bc = complex(n_bc, -abs(k_bc))
    rows = [
        compute_lc2010_point(
            d_core_nm=d_core_nm,
            d_shell_nm=d_shell_nm,
            wavelength_nm=float(w),
            gsd=gsd,
            m_bc=m_bc,
            n_shell=N_SHELL_LC2010,
            k_scale=k_scale,
            n_pts=35,
        )
        for w in wavs
    ]
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def cached_clear_aae_phase_map(
    wav_1: float,
    wav_2: float,
    gsd: float,
    n_bc: float,
    k_bc: float,
    n_dc: int = 25,
    n_rsc: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算透明包覆 (C_Clear, k=0) 在 (D_core, R_sc) 相空间上的双波长 AAE 矩阵（复现 Fig. 8a）。"""
    dc_grid = np.linspace(50.0, 300.0, n_dc)
    rsc_grid = np.linspace(1.0, 3.5, n_rsc)
    m_bc = complex(n_bc, -abs(k_bc))
    m_clr = complex(N_SHELL_LC2010, 0.0)
    aae_mat = np.zeros((n_rsc, n_dc), dtype=float)

    for i, r_sc in enumerate(rsc_grid):
        for j, dc in enumerate(dc_grid):
            r1 = integrate_lognormal(dc, r_sc, gsd, wav_1, m_core=m_bc, m_shell=m_clr, n_pts=31)
            r2 = integrate_lognormal(dc, r_sc, gsd, wav_2, m_core=m_bc, m_shell=m_clr, n_pts=31)
            aae_mat[i, j] = calc_aae_pair(r1["C_abs"], r2["C_abs"], wav_1, wav_2)
    return dc_grid, rsc_grid, aae_mat


@st.cache_data(show_spinner=False)
def cached_aae_vs_kbrc_curves(
    wav_1: float,
    wav_2: float,
    r_sc: float,
    gsd: float,
    n_bc: float,
    k_bc: float,
) -> pd.DataFrame:
    """计算不同核径下 AAE 随短波棕碳虚部 k_Brown(λ1) 演化的曲线族（复现 Fig. 9）。"""
    dc_family = [70.0, 100.0, 150.0, 200.0, 260.0]
    k1_grid = np.linspace(0.0, 0.12, 25)
    k1_ref_lc = float(k_brown_lc2010(wav_1, scale=1.0))
    m_bc = complex(n_bc, -abs(k_bc))
    rows = []

    for dc in dc_family:
        for k1 in k1_grid:
            scale_factor = (k1 / k1_ref_lc) if k1_ref_lc > 0 else 0.0
            k2 = float(k_brown_lc2010(wav_2, scale=scale_factor))
            m_sh_1 = complex(N_SHELL_LC2010, -k1)
            m_sh_2 = complex(N_SHELL_LC2010, -k2)
            res_1 = integrate_lognormal(dc, r_sc, gsd, wav_1, m_core=m_bc, m_shell=m_sh_1, n_pts=33)
            res_2 = integrate_lognormal(dc, r_sc, gsd, wav_2, m_core=m_bc, m_shell=m_sh_2, n_pts=33)
            aae_val = calc_aae_pair(res_1["C_abs"], res_2["C_abs"], wav_1, wav_2)
            rows.append(
                {
                    "D_core_nm": dc,
                    "k_short": float(k1),
                    "k_long": k2,
                    "R_sc": r_sc,
                    "GSD": gsd,
                    "AAE": aae_val,
                    "SSA_short": res_1["SSA"],
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def cached_pas_crd_simulation(
    wav_1: float,
    wav_2: float,
    wav_3: float,
    dc_nm: float,
    r_sc: float,
    k_405: float,
    gsd: float,
    n_bc: float,
    k_bc: float,
) -> Tuple[dict, pd.DataFrame]:
    """计算 Tab 4 PAS-CRD 台架规划所需的离散波长光学量与全光谱曲线。"""
    m_bc = complex(n_bc, -abs(k_bc))
    m_clr = complex(N_SHELL_LC2010, 0.0)
    k405_base = float(k_brown_lc2010(405.0, scale=1.0))
    scale_brc = k_405 / k405_base if k405_base > 0 else 1.0

    def eval_at(wav: float) -> dict:
        k_w = float(k_brown_lc2010(wav, scale=scale_brc))
        m_brc = complex(N_SHELL_LC2010, -k_w)
        clr = integrate_lognormal(dc_nm, r_sc, gsd, wav, m_core=m_bc, m_shell=m_clr, n_pts=37)
        brc = integrate_lognormal(dc_nm, r_sc, gsd, wav, m_core=m_bc, m_shell=m_brc, n_pts=37)
        bare = integrate_lognormal(dc_nm, 1.0, gsd, wav, m_core=m_bc, m_shell=m_bc, n_pts=37)
        return {"wav": wav, "k_brc": k_w, "clr": clr, "brc": brc, "bare": bare}

    p1 = eval_at(wav_1)
    p2 = eval_at(wav_2)
    p3 = eval_at(wav_3)

    wav_scan = np.unique(np.sort(np.concatenate([np.linspace(370.0, 760.0, 60), [wav_1, wav_2, wav_3, 405.0]])))
    spec_rows = []
    for w in wav_scan:
        pt = eval_at(float(w))
        spec_rows.append(
            {
                "wavelength_nm": float(w),
                "k_BrC": pt["k_brc"],
                "C_abs_BareBC_nm2": pt["bare"]["C_abs"],
                "C_abs_ClearC_nm2": pt["clr"]["C_abs"],
                "C_ext_ClearC_nm2": pt["clr"]["C_ext"],
                "SSA_ClearC": pt["clr"]["SSA"],
                "C_abs_BrC_nm2": pt["brc"]["C_abs"],
                "C_ext_BrC_nm2": pt["brc"]["C_ext"],
                "SSA_BrC": pt["brc"]["SSA"],
            }
        )
    return {"p1": p1, "p2": p2, "p3": p3, "scale_brc": scale_brc}, pd.DataFrame(spec_rows)


# ===================== Session State 初始化与预设回调 =====================
DEFAULT_STATE = {
    # Tab 1
    "t1_material": "黑碳 BC",
    "t1_n": 1.85,
    "t1_k": 0.71,
    "t1_rho": 1.80,
    "t1_dp": 150.0,
    "t1_wav": 405.0,
    # Tab 2
    "t2_dcore": 300.0,
    "t2_dshell": 500.0,
    "t2_nbc": 1.85,
    "t2_kbc": 0.71,
    "t2_kscale": 1.00,
    "t2_gsd": 1.1,
    # Tab 3
    "t3_wav_preset": "380 / 750 nm (Lack & Cappa 默认)",
    "t3_gsd": 1.1,
    "t3_rsc": 2.0,
    # Tab 4
    "t4_w1": 405.0,
    "t4_w2": 662.0,
    "t4_use_w3": True,
    "t4_w3": 532.0,
    "t4_pas_err": 5.0,
    "t4_crd_err": 2.0,
    "t4_dc": 150.0,
    "t4_rsc": 1.60,
    "t4_k405": 0.06,
    "t4_gsd": 1.1,
    "active_preset_name": "Lack & Cappa Fig.3 基准",
}

for k_st, v_st in DEFAULT_STATE.items():
    if k_st not in st.session_state:
        st.session_state[k_st] = v_st

MATERIAL_PRESETS = {
    "黑碳 BC": (1.85, 0.71, 1.80),
    "硫酸铵/透明有机物": (1.55, 0.00, 1.50),
    "棕碳 BrC": (1.55, 0.05, 1.35),
    "沙尘": (1.53, 0.004, 2.60),
}


def on_material_change() -> None:
    mat = st.session_state["t1_material"]
    if mat in MATERIAL_PRESETS:
        n_v, k_v, rho_v = MATERIAL_PRESETS[mat]
        st.session_state["t1_n"] = n_v
        st.session_state["t1_k"] = k_v
        st.session_state["t1_rho"] = rho_v


def apply_global_preset(preset_key: str) -> None:
    if preset_key == "lc_fig3":
        st.session_state.update(
            {
                "t2_dcore": 300.0,
                "t2_dshell": 500.0,
                "t2_nbc": 1.85,
                "t2_kbc": 0.71,
                "t2_kscale": 1.00,
                "t2_gsd": 1.1,
                "t3_wav_preset": "380 / 750 nm (Lack & Cappa 默认)",
                "t3_gsd": 1.1,
                "t3_rsc": 2.0,
                "t4_dc": 300.0,
                "t4_rsc": 1.67,
                "t4_k405": 0.05,
                "t4_gsd": 1.1,
                "active_preset_name": "Lack & Cappa Fig.3 基准",
            }
        )
    elif preset_key == "atm_regime3":
        st.session_state.update(
            {
                "t2_dcore": 150.0,
                "t2_dshell": 300.0,
                "t2_nbc": 1.85,
                "t2_kbc": 0.71,
                "t2_kscale": 1.00,
                "t2_gsd": 1.7,
                "t3_wav_preset": "405 / 662 nm (PAS-CRD 常用)",
                "t3_gsd": 1.7,
                "t3_rsc": 2.0,
                "t4_dc": 150.0,
                "t4_rsc": 2.00,
                "t4_k405": 0.06,
                "t4_gsd": 1.7,
                "active_preset_name": "典型大气 Regime 3 (宽谱老化)",
            }
        )
    elif preset_key == "lab_dma":
        st.session_state.update(
            {
                "t1_material": "黑碳 BC",
                "t1_n": 1.85,
                "t1_k": 0.71,
                "t1_rho": 1.80,
                "t1_dp": 150.0,
                "t1_wav": 405.0,
                "t2_dcore": 150.0,
                "t2_dshell": 240.0,
                "t2_nbc": 1.85,
                "t2_kbc": 0.71,
                "t2_kscale": 1.00,
                "t2_gsd": 1.0,
                "t3_wav_preset": "405 / 662 nm (PAS-CRD 常用)",
                "t3_gsd": 1.0,
                "t3_rsc": 1.6,
                "t4_dc": 150.0,
                "t4_rsc": 1.60,
                "t4_k405": 0.06,
                "t4_gsd": 1.0,
                "active_preset_name": "实验室 DMA 单分散基准",
            }
        )


# ===================== 左侧边栏：品牌状态徽章与一键预设 =====================
with st.sidebar:
    st.markdown("## 🔬 CarbonOptics-Lab")
    st.caption("碳质气溶胶多尺度 Mie 光学仿真与 PAS-CRD 实验规划平台")

    test_report = cached_self_test()
    if test_report["all_passed"]:
        st.markdown('<span class="badge-pass">✔ 物理内核自检: 4/4 PASS</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-fail">✘ 物理内核自检异常</span>', unsafe_allow_html=True)

    with st.expander("查看 4 项物理极限自检详情", expanded=False):
        for item in test_report["tests"]:
            icon = "🟢" if item["passed"] else "🔴"
            st.markdown(f"**{icon} {item['id']}. {item['name']}**  \n`{item['metric']}` *(判据: {item['criterion']})*")

    st.divider()
    st.markdown("### ⚡ 一键预设工况")
    st.caption(f"当前激活预设：**{st.session_state['active_preset_name']}**")

    st.button(
        "🎯 Lack & Cappa Fig.3 基准",
        width="stretch",
        on_click=apply_global_preset,
        args=("lc_fig3",),
        help="Dc=300 nm, Ds=500 nm, GSD=1.1, 380/750 nm",
    )
    st.button(
        "🌫️ 典型大气 Regime 3",
        width="stretch",
        on_click=apply_global_preset,
        args=("atm_regime3",),
        help="Dc=150 nm, Ds=300 nm (Rsc=2.0), GSD=1.7 燃烧源宽谱厚包覆",
    )
    st.button(
        "🧪 实验室 DMA 单分散",
        width="stretch",
        on_click=apply_global_preset,
        args=("lab_dma",),
        help="Dc=150 nm, Ds=240 nm (Rsc=1.6), GSD=1.0 准单分散台架工况",
    )

    st.divider()
    st.markdown(
        """
        **方法学基准文献**
        - Bohren & Huffman (1983), *Absorption and Scattering of Light by Small Particles* (BHMIE / BHCOAT)
        - Lack & Cappa (2010), *Atmos. Chem. Phys.*, 10, 4207–4220
        - Bond & Bergstrom (2006), *Aerosol Sci. Tech.*, 40, 27–67
        """
    )


# ===================== 页面顶部标题与四大功能标签页 =====================
st.markdown(
    "## CarbonOptics-Lab：气溶胶 Mie 散射与 PAS-CRD 实验规划平台"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔵 Tab 1: 经典均质球 Mie 散射 (BHMIE)",
        "🟠 Tab 2: 核-壳透镜与棕碳屏蔽 (LC2010 Fig.3)",
        "🗺️ Tab 3: AAE 误判边界与交互相图 (Fig.8a / Fig.9)",
        "🛠️ Tab 4: PAS-CRD 实验室规划与避坑工作台",
    ]
)

# =====================================================================
# Tab 1：经典均质球 Mie 散射（BHMIE）
# =====================================================================
with tab1:
    with st.container():
        c1, c2, c3, c4, c5 = st.columns([1.3, 1.0, 1.0, 1.0, 1.2])
        with c1:
            st.selectbox(
                "预设气溶胶物质",
                options=["黑碳 BC", "硫酸铵/透明有机物", "棕碳 BrC", "沙尘", "自定义"],
                key="t1_material",
                on_change=on_material_change,
            )
        with c2:
            n_t1 = st.number_input("折射率实部 n", min_value=1.01, max_value=3.00, step=0.01, format="%.3f", key="t1_n")
        with c3:
            k_t1 = st.number_input("折射率虚部 k", min_value=0.000, max_value=2.000, step=0.005, format="%.4f", key="t1_k")
        with c4:
            rho_t1 = st.number_input(
                "颗粒密度 ρ (g/cm³)", min_value=0.50, max_value=4.00, step=0.05, format="%.2f", key="t1_rho"
            )
        with c5:
            x_axis_mode = st.radio("左图横轴标度", options=["粒径 D_p (nm)", "尺度参数 x"], horizontal=True)

        s1, s2, s3, s4 = st.columns([1.3, 1.3, 1.3, 1.1])
        with s1:
            dp_ref = st.slider("当前评估粒径 D_p (nm)", min_value=10.0, max_value=2500.0, step=5.0, key="t1_dp")
        with s2:
            wav_ref = st.slider("当前评估波长 λ (nm)", min_value=350.0, max_value=850.0, step=5.0, key="t1_wav")
        with s3:
            d_scan_range = st.slider("粒径扫描范围 (nm)", min_value=10.0, max_value=3000.0, value=(15.0, 1500.0), step=5.0)
        with s4:
            brc_disp_flag = st.checkbox(
                "光谱扫描启用 BrC 色散",
                value=(st.session_state["t1_material"] == "棕碳 BrC"),
                help="勾选后右图波长扫描按 Lack & Cappa (2010) 棕碳色散曲线缩放 k(λ)；不勾选则保持常数 k。",
            )

    # 单点精确计算
    x_curr = float(np.pi * dp_ref / wav_ref)
    res_curr = bhmie(complex(n_t1, -abs(k_t1)), x_curr)
    mac_curr = (1500.0 * res_curr.Q_abs) / (rho_t1 * dp_ref)

    if x_curr < 0.30:
        regime_label = "瑞利散射区 (x < 0.3)"
    elif x_curr <= 15.0:
        regime_label = "米氏共振区 (0.3 ≤ x ≤ 15)"
    else:
        regime_label = "几何光学趋近区 (x > 15)"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("消光效率因子 Q_ext", f"{res_curr.Q_ext:.4f}", f"散射效率 Q_sca = {res_curr.Q_sca:.4f}", "blue")
    with k2:
        render_kpi_card("吸收效率因子 Q_abs", f"{res_curr.Q_abs:.4f}", f"后向散射效率 Q_back = {res_curr.Q_back:.4f}", "red")
    with k3:
        render_kpi_card("单次散射反照率 SSA", f"{res_curr.SSA:.4f}", f"不对称因子 g = {res_curr.g:.4f}", "green")
    with k4:
        render_kpi_card(
            "质量吸收截面 MAC",
            f"{mac_curr:.2f} m²/g",
            f"x = {x_curr:.3f} ｜ {regime_label}",
            "amber",
        )

    df_size = cached_bhmie_size_sweep(n_t1, k_t1, rho_t1, wav_ref, d_scan_range[0], d_scan_range[1])
    df_spec = cached_bhmie_spectral_sweep(n_t1, k_t1, rho_t1, dp_ref, use_lc2010_dispersion=brc_disp_flag)

    col_l1, col_r1 = st.columns(2)
    with col_l1:
        x_col = "D_nm" if x_axis_mode == "粒径 D_p (nm)" else "x"
        x_title = "颗粒直径 D_p (nm)" if x_col == "D_nm" else f"尺度参数 x = π D_p / λ (λ = {wav_ref:.0f} nm)"
        x_marker = dp_ref if x_col == "D_nm" else x_curr

        fig1_l = go.Figure()
        fig1_l.add_trace(go.Scatter(x=df_size[x_col], y=df_size["Q_ext"], name="Q_ext (总消光)", line=dict(color="#58A6FF", width=2.5)))
        fig1_l.add_trace(go.Scatter(x=df_size[x_col], y=df_size["Q_sca"], name="Q_sca (散射)", line=dict(color="#3FB950", width=2.2, dash="dash")))
        fig1_l.add_trace(go.Scatter(x=df_size[x_col], y=df_size["Q_abs"], name="Q_abs (吸收)", line=dict(color="#FF4B4B", width=2.3)))
        fig1_l.add_trace(go.Scatter(x=df_size[x_col], y=df_size["Q_back"], name="Q_back (后向散射)", line=dict(color="#BC8CFF", width=1.6, dash="dot")))
        fig1_l.add_vline(x=x_marker, line_dash="dashdot", line_color="#F0F6FC", opacity=0.65, annotation_text=f"当前点 ({x_marker:.2f})")
        apply_dark_plotly_layout(fig1_l, f"均质球米氏效率因子振荡曲线 (m = {n_t1:.2f} - {k_t1:.3f}i)")
        fig1_l.update_xaxes(title_text=x_title)
        fig1_l.update_yaxes(title_text="光学效率因子 Q")
        st.plotly_chart(fig1_l, width="stretch")

    with col_r1:
        fig1_r = make_subplots(specs=[[{"secondary_y": True}]])
        fig1_r.add_trace(
            go.Scatter(x=df_spec["wavelength_nm"], y=df_spec["SSA"], name="单次散射反照率 SSA", line=dict(color="#3FB950", width=2.6)),
            secondary_y=False,
        )
        fig1_r.add_trace(
            go.Scatter(x=df_spec["wavelength_nm"], y=df_spec["g"], name="不对称因子 g = <cosθ>", line=dict(color="#FFA657", width=2.3, dash="dashdot")),
            secondary_y=True,
        )
        fig1_r.add_vline(x=wav_ref, line_dash="dot", line_color="#F0F6FC", opacity=0.6, annotation_text=f"λ={wav_ref:.0f} nm")
        apply_dark_plotly_layout(fig1_r, f"SSA 与不对称因子 g 光谱响应 (固定粒径 D_p = {dp_ref:.0f} nm)")
        fig1_r.update_layout(
            margin=dict(l=56, r=56, t=82, b=50),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(22, 27, 34, 0.86)",
                bordercolor="#30363D",
                borderwidth=1,
                font=dict(size=11),
            ),
        )
        fig1_r.update_xaxes(title_text="入射波长 λ (nm)")
        fig1_r.update_yaxes(title_text="单次散射反照率 SSA", range=[0.0, 1.0], dtick=0.2, secondary_y=False)
        fig1_r.update_yaxes(
            title_text="散射不对称因子 g",
            range=[0.0, 1.0],
            tick0=0.0,
            dtick=0.2,
            showgrid=False,
            secondary_y=True,
        )
        st.plotly_chart(fig1_r, width="stretch")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "📥 下载粒径扫描 Mie 数据 (CSV)",
            data=df_size.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"bhmie_size_sweep_{int(wav_ref)}nm.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "📥 下载光谱 SSA & g 数据 (CSV)",
            data=df_spec.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"bhmie_spectral_Dp{int(dp_ref)}nm.csv",
            mime="text/csv",
            width="stretch",
        )


# =====================================================================
# Tab 2：核-壳透镜与棕碳屏蔽（Lack & Cappa 2010 复现）
# =====================================================================
with tab2:
    tc1, tc2, tc3, tc4, tc5 = st.columns([1.2, 1.2, 1.1, 1.1, 1.1])
    with tc1:
        dc_t2 = st.slider("黑碳核几何中位径 d_core (nm)", min_value=50.0, max_value=450.0, step=5.0, key="t2_dcore")
    with tc2:
        # 保证外径不小于核径
        if st.session_state["t2_dshell"] < dc_t2:
            st.session_state["t2_dshell"] = dc_t2
        ds_t2 = st.slider("包覆后颗粒外径 d_shell (nm)", min_value=float(dc_t2), max_value=900.0, step=5.0, key="t2_dshell")
    with tc3:
        nbc_t2 = st.number_input("黑碳核实部 n_BC", min_value=1.50, max_value=2.20, step=0.05, format="%.2f", key="t2_nbc")
        kbc_t2 = st.number_input("黑碳核虚部 k_BC", min_value=0.30, max_value=1.20, step=0.02, format="%.2f", key="t2_kbc")
    with tc4:
        kscale_t2 = st.slider("棕碳 k_Brown 缩放倍率", min_value=0.50, max_value=1.50, step=0.05, key="t2_kscale")
    with tc5:
        gsd_options_t2 = [1.0, 1.1, 1.7]
        if st.session_state["t2_gsd"] not in gsd_options_t2:
            st.session_state["t2_gsd"] = 1.1
        gsd_t2 = st.radio("粒径分布几何标准差 GSD", options=gsd_options_t2, key="t2_gsd", horizontal=False)

    rsc_t2 = ds_t2 / dc_t2
    vol_ratio_t2 = rsc_t2 ** 3 - 1.0
    st.markdown(
        f"""
        <div class="section-note">
            📐 <b>几何包覆状态联动指标：</b>
            壳核外径比 <code>R_sc = d_shell / d_core = {rsc_t2:.3f}</code> ｜
            壳层单侧厚度 <code>Δr = {0.5*(ds_t2 - dc_t2):.1f} nm</code> ｜
            壳核体积比 <code>V_shell / V_core = {vol_ratio_t2:.2f}</code> ｜
            400 nm 处棕碳虚部 <code>k_Brown(400 nm) = {k_brown_lc2010(400.0, scale=kscale_t2):.4f}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_lc = cached_lc2010_spectrum(dc_t2, ds_t2, nbc_t2, kbc_t2, kscale_t2, gsd_t2)
    row_400 = df_lc.iloc[(df_lc["wavelength_nm"] - 400.0).abs().argsort()[:1]].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "400 nm 透明壳增强 E_Abs-CL",
            f"{row_400['E_Abs_CL']:.3f}",
            f"纯透镜放大效应 (+{(row_400['E_Abs_CL']-1)*100:.1f}%)",
            "blue",
        )
    with m2:
        render_kpi_card(
            "400 nm 净内混增强 E_Abs-BR-X",
            f"{row_400['E_Abs_BR_X']:.3f}",
            f"总棕碳增强 E_Abs-BR = {row_400['E_Abs_BR']:.3f}",
            "red",
        )
    with m3:
        render_kpi_card(
            "400 nm 透镜保留率 E_Abs-Remaining",
            f"{row_400['E_Abs_Remaining']:.3f}",
            f"透镜放大被屏蔽 {(1.0 - row_400['E_Abs_Remaining'])*100:.1f}%",
            "amber",
        )
    with m4:
        render_kpi_card(
            "400 nm 内外混偏差 ΔSSA",
            f"{row_400['delta_SSA']:+.4f}",
            f"SSA_ext={row_400['SSA_ext_BR']:.3f} vs SSA_int={row_400['SSA_int_BR']:.3f}",
            "green",
        )

    col_l2, col_r2 = st.columns(2)
    with col_l2:
        fig2_l = make_subplots(specs=[[{"secondary_y": True}]])
        fig2_l.add_trace(
            go.Scatter(
                x=df_lc["wavelength_nm"],
                y=df_lc["E_Abs_CL"],
                name="E_Abs-CL (透明壳透镜增强)",
                line=dict(color="#58A6FF", width=2.5),
            ),
            secondary_y=False,
        )
        fig2_l.add_trace(
            go.Scatter(
                x=df_lc["wavelength_nm"],
                y=df_lc["E_Abs_BR"],
                name="E_Abs-BR (棕碳壳总增强)",
                line=dict(color="#FF7B72", width=2.7),
            ),
            secondary_y=False,
        )
        fig2_l.add_trace(
            go.Scatter(
                x=df_lc["wavelength_nm"],
                y=df_lc["E_Abs_BR_X"],
                name="E_Abs-BR-X (扣除外混 BrC 后净增强)",
                line=dict(color="#FFA657", width=2.4, dash="dash"),
            ),
            secondary_y=False,
        )
        fig2_l.add_trace(
            go.Scatter(
                x=df_lc["wavelength_nm"],
                y=df_lc["E_Abs_Remaining"],
                name="E_Abs-Remaining (右轴: 透镜保留率)",
                line=dict(color="#3FB950", width=2.5, dash="dot"),
            ),
            secondary_y=True,
        )
        fig2_l.add_hline(y=1.0, line_dash="dot", line_color="#8B949E", opacity=0.7, secondary_y=False)
        apply_dark_plotly_layout(
            fig2_l,
            f"Lack & Cappa (2010) Fig. 3 复现：吸收增强与棕碳屏蔽谱 (Dc={dc_t2:.0f} nm, Ds={ds_t2:.0f} nm)",
        )
        fig2_l.update_xaxes(title_text="波长 λ (nm)", range=[380, 750])
        fig2_l.update_yaxes(title_text="吸收增强因子 E_Abs", secondary_y=False)
        fig2_l.update_yaxes(title_text="透镜增强保留率 E_Abs-Remaining", range=[0.0, 1.08], showgrid=False, secondary_y=True)
        st.plotly_chart(fig2_l, width="stretch")

    with col_r2:
        fig2_r = go.Figure()
        fig2_r.add_trace(
            go.Scatter(
                x=df_lc["wavelength_nm"],
                y=df_lc["SSA_ext_BR"],
                name="等质量外混 (BC + 独立 BrC 球)",
                line=dict(color="#3FB950", width=2.6, dash="dash"),
            )
        )
        fig2_r.add_trace(
            go.Scatter(
                x=df_lc["wavelength_nm"],
                y=df_lc["SSA_int_BR"],
                name="核-壳内混 (BrC 包覆 BC)",
                line=dict(color="#FF4B4B", width=2.7),
                fill="tonexty",
                fillcolor="rgba(255, 75, 75, 0.12)",
            )
        )
        fig2_r.add_trace(
            go.Scatter(
                x=df_lc["wavelength_nm"],
                y=df_lc["SSA_int_CL"],
                name="核-壳内混 (Clear C 透明壳)",
                line=dict(color="#58A6FF", width=2.1, dash="dot"),
            )
        )
        fig2_r.add_trace(
            go.Scatter(
                x=df_lc["wavelength_nm"],
                y=df_lc["SSA_bare_BC"],
                name="未包覆裸黑碳核 (Bare BC)",
                line=dict(color="#8B949E", width=1.6, dash="dashdot"),
            )
        )
        apply_dark_plotly_layout(fig2_r, "内混核-壳 vs 等质量外混颗粒光谱 SSA 对比 (阴影: ΔSSA)")
        fig2_r.update_xaxes(title_text="波长 λ (nm)", range=[380, 750])
        fig2_r.update_yaxes(title_text="单次散射反照率 SSA", range=[0.0, 1.0])
        st.plotly_chart(fig2_r, width="stretch")

    st.download_button(
        "📥 下载 Lack & Cappa (2010) 380–750 nm 核-壳与外混完整光谱表 (CSV)",
        data=df_lc.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"lc2010_fig3_Dc{int(dc_t2)}_Ds{int(ds_t2)}_GSD{gsd_t2}.csv",
        mime="text/csv",
    )


# =====================================================================
# Tab 3：AAE 误判边界与交互相图（Fig. 8a / Fig. 9）
# =====================================================================
with tab3:
    p1_col, p2_col, p3_col, p4_col = st.columns([1.4, 1.1, 1.1, 1.2])
    with p1_col:
        wav_preset = st.selectbox(
            "双波长反演组合 (λ1 / λ2)",
            options=[
                "380 / 750 nm (Lack & Cappa 默认)",
                "405 / 662 nm (PAS-CRD 常用)",
                "405 / 532 nm (短中波组合)",
                "自定义双波长",
            ],
            key="t3_wav_preset",
        )
    with p2_col:
        if wav_preset.startswith("380"):
            w1_t3, w2_t3 = 380.0, 750.0
            st.info("当前双波长：**380 / 750 nm**")
        elif wav_preset.startswith("405 / 662"):
            w1_t3, w2_t3 = 405.0, 662.0
            st.info("当前双波长：**405 / 662 nm**")
        elif wav_preset.startswith("405 / 532"):
            w1_t3, w2_t3 = 405.0, 532.0
            st.info("当前双波长：**405 / 532 nm**")
        else:
            w1_t3 = st.number_input("短波 λ1 (nm)", min_value=350.0, max_value=600.0, value=405.0, step=5.0)
            w2_t3 = st.number_input("长波 λ2 (nm)", min_value=500.0, max_value=850.0, value=662.0, step=5.0)

    with p3_col:
        gsd_t3 = st.selectbox("粒径分布 GSD", options=[1.0, 1.1, 1.5, 1.7], key="t3_gsd")
    with p4_col:
        rsc_mode = st.selectbox("右图壳核比 R_sc 选择", options=["1.6", "2.0", "3.0", "4.0", "自定义滑块"], index=1)
        if rsc_mode == "自定义滑块":
            rsc_t3 = st.slider("自定义 R_sc", min_value=1.1, max_value=4.0, value=float(st.session_state["t3_rsc"]), step=0.1)
        else:
            rsc_t3 = float(rsc_mode)
            st.session_state["t3_rsc"] = rsc_t3

    dc_grid, rsc_grid, aae_clear_mat = cached_clear_aae_phase_map(
        w1_t3, w2_t3, gsd_t3, st.session_state["t2_nbc"], st.session_state["t2_kbc"]
    )
    df_fig9 = cached_aae_vs_kbrc_curves(
        w1_t3, w2_t3, rsc_t3, gsd_t3, st.session_state["t2_nbc"], st.session_state["t2_kbc"]
    )

    col_l3, col_r3 = st.columns(2)
    with col_l3:
        fig3_l = go.Figure()
        fig3_l.add_trace(
            go.Contour(
                x=dc_grid,
                y=rsc_grid,
                z=aae_clear_mat,
                colorscale="RdBu_r",
                zmid=1.0,
                contours=dict(coloring="heatmap", showlabels=True, labelfont=dict(size=10, color="white")),
                colorbar=dict(title=f"AAE ({int(w1_t3)}/{int(w2_t3)})"),
                hovertemplate="D_core=%{x:.0f} nm<br>R_sc=%{y:.2f}<br>Clear C AAE=%{z:.3f}<extra></extra>",
            )
        )
        # 叠加 AAE = 1.0 与 AAE = 1.6 关键警戒线
        fig3_l.add_trace(
            go.Contour(
                x=dc_grid,
                y=rsc_grid,
                z=aae_clear_mat,
                contours=dict(coloring="none", start=1.0, end=1.6, size=0.6, showlabels=True, labelfont=dict(size=12, color="#FFD700")),
                line=dict(color="#FFD700", width=3.0, dash="dash"),
                showscale=False,
                hoverinfo="skip",
                name="AAE=1.0 / 1.6 警戒线",
            )
        )
        apply_dark_plotly_layout(
            fig3_l,
            f"Fig. 8a 复现：透明包覆 (C_Clear, k=0) 双波长 AAE 透镜伪偏置相图 (GSD={gsd_t3})",
            height=470,
        )
        fig3_l.update_xaxes(title_text="黑碳核几何中位径 D_core (nm)")
        fig3_l.update_yaxes(title_text="壳核外径比 R_sc = D_shell / D_core")
        st.plotly_chart(fig3_l, width="stretch")

    with col_r3:
        fig3_r = go.Figure()
        ymax_r = max(2.4, float(df_fig9["AAE"].max()) + 0.18)
        ymin_r = min(0.0, float(df_fig9["AAE"].min()) - 0.1)

        # 三大归因风险背景色带
        fig3_r.add_hrect(
            y0=ymin_r,
            y1=1.0,
            fillcolor="rgba(88, 166, 255, 0.10)",
            line_width=0,
            annotation_text="AAE < 1.0：棕碳漏检 / 大核暗化区",
            annotation_position="bottom right",
        )
        fig3_r.add_hrect(
            y0=1.0,
            y1=1.6,
            fillcolor="rgba(210, 153, 34, 0.13)",
            line_width=0,
            annotation_text="1.0 ~ 1.6：透镜–棕碳归因模糊区",
            annotation_position="top right",
        )
        fig3_r.add_hrect(
            y0=1.6,
            y1=ymax_r,
            fillcolor="rgba(255, 75, 75, 0.11)",
            line_width=0,
            annotation_text="> 1.6：确信棕碳检出区",
            annotation_position="top left",
        )
        fig3_r.add_hline(y=1.0, line_dash="dash", line_color="#58A6FF", line_width=1.4)
        fig3_r.add_hline(y=1.6, line_dash="dash", line_color="#FF4B4B", line_width=1.6)

        palette_f9 = ["#58A6FF", "#3FB950", "#FFA657", "#FF7B72", "#BC8CFF"]
        for idx, dc_val in enumerate(sorted(df_fig9["D_core_nm"].unique())):
            sub_f9 = df_fig9[df_fig9["D_core_nm"] == dc_val]
            fig3_r.add_trace(
                go.Scatter(
                    x=sub_f9["k_short"],
                    y=sub_f9["AAE"],
                    mode="lines+markers",
                    marker=dict(size=5),
                    line=dict(color=palette_f9[idx % len(palette_f9)], width=2.4),
                    name=f"D_core = {int(dc_val)} nm",
                )
            )

        apply_dark_plotly_layout(
            fig3_r,
            f"Fig. 9 复现：不同核径下 AAE 随 k_Brown({int(w1_t3)} nm) 响应族 (R_sc={rsc_t3:.1f}, GSD={gsd_t3})",
            height=470,
        )
        fig3_r.update_xaxes(title_text=f"短波棕碳虚部 k_Brown ({int(w1_t3)} nm)")
        fig3_r.update_yaxes(title_text=f"吸收 Ångström 指数 AAE ({int(w1_t3)}/{int(w2_t3)})", range=[ymin_r, ymax_r])
        st.plotly_chart(fig3_r, width="stretch")


# =====================================================================
# Tab 4：PAS-CRD 实验室规划与避坑工作台
# =====================================================================
with tab4:
    st.markdown("#### 🎛️ 台架波长、仪器精度与拟测气溶胶参数设定")
    w_c1, w_c2, w_c3, w_c4 = st.columns([1.1, 1.1, 1.3, 1.1])
    with w_c1:
        w1_lab = st.number_input("短波通道 λ1 (nm)", min_value=355.0, max_value=550.0, step=1.0, key="t4_w1")
    with w_c2:
        w2_lab = st.number_input("长波通道 λ2 (nm)", min_value=550.0, max_value=850.0, step=1.0, key="t4_w2")
    with w_c3:
        use_w3 = st.checkbox("启用第三激光波长 λ3 (用于三波长拟合)", key="t4_use_w3")
        w3_lab = st.number_input(
            "中间波长 λ3 (nm)",
            min_value=420.0,
            max_value=700.0,
            step=1.0,
            key="t4_w3",
            disabled=not use_w3,
        )
    with w_c4:
        gsd_lab = st.selectbox("待测气溶胶 GSD", options=[1.0, 1.1, 1.5, 1.7], key="t4_gsd")

    e_c1, e_c2, e_c3, e_c4, e_c5 = st.columns(5)
    with e_c1:
        pas_err_pct = st.slider("PAS 吸收相对误差 (%)", min_value=1.0, max_value=15.0, step=0.5, key="t4_pas_err")
    with e_c2:
        crd_err_pct = st.slider("CRD 消光相对误差 (%)", min_value=0.5, max_value=10.0, step=0.5, key="t4_crd_err")
    with e_c3:
        dc_lab = st.slider("拟测核径 D_c (nm)", min_value=50.0, max_value=300.0, step=5.0, key="t4_dc")
    with e_c4:
        rsc_lab = st.slider("拟测包覆比 R_sc", min_value=1.05, max_value=2.80, step=0.05, key="t4_rsc")
    with e_c5:
        k405_lab = st.slider("拟测棕碳 k_405", min_value=0.005, max_value=0.150, step=0.005, format="%.3f", key="t4_k405")

    w3_effective = float(w3_lab) if use_w3 else 0.5 * (w1_lab + w2_lab)
    pts_lab, df_lab_spec = cached_pas_crd_simulation(
        w1_lab,
        w2_lab,
        w3_effective,
        dc_lab,
        rsc_lab,
        k405_lab,
        gsd_lab,
        st.session_state["t2_nbc"],
        st.session_state["t2_kbc"],
    )
    p1, p2, p3 = pts_lab["p1"], pts_lab["p2"], pts_lab["p3"]

    # ---------------- 功能 1：实验可行性体检 (信号 vs 仪器合成噪声) ----------------
    ssa_clr_1 = p1["clr"]["SSA"]
    ssa_brc_1 = p1["brc"]["SSA"]
    delta_ssa_sig = abs(ssa_clr_1 - ssa_brc_1)

    eps_pas = pas_err_pct / 100.0
    eps_crd = crd_err_pct / 100.0
    # SSA = 1 - b_abs / b_ext 的一阶误差传递: σ_SSA = (1 - SSA) * sqrt(eps_PAS^2 + eps_CRD^2)
    sigma_ssa_brc = (1.0 - ssa_brc_1) * float(np.hypot(eps_pas, eps_crd))
    sigma_ssa_clr = (1.0 - ssa_clr_1) * float(np.hypot(eps_pas, eps_crd))
    sigma_delta_ssa = float(np.hypot(sigma_ssa_brc, sigma_ssa_clr))

    aae_2w_clr = calc_aae_pair(p1["clr"]["C_abs"], p2["clr"]["C_abs"], w1_lab, w2_lab)
    aae_2w_brc = calc_aae_pair(p1["brc"]["C_abs"], p2["brc"]["C_abs"], w1_lab, w2_lab)
    delta_aae_sig = abs(aae_2w_brc - aae_2w_clr)

    # 双波长 PAS AAE 合成标准不确定度: σ_AAE = sqrt(2) * eps_PAS / |ln(λ1/λ2)|
    sigma_aae_single = float(np.sqrt(2.0) * eps_pas / abs(np.log(w1_lab / w2_lab)))
    sigma_delta_aae = float(np.sqrt(2.0) * sigma_aae_single)

    snr_ssa = delta_ssa_sig / sigma_ssa_brc if sigma_ssa_brc > 0 else 0.0
    snr_aae = delta_aae_sig / sigma_aae_single if sigma_aae_single > 0 else 0.0
    best_snr = max(snr_ssa, snr_aae)

    st.markdown("### 🩺 功能 1：PAS-CRD 台架信噪比与实验可行性体检")
    if best_snr >= 1.5:
        st.markdown(
            f"""
            <div class="diag-ok">
                <b>✅ 诊断结论：信噪比充足，推荐开展测量！</b><br>
                当前工况下棕碳相对透明包覆在 {w1_lab:.0f} nm 处引起 <b>|ΔSSA| = {delta_ssa_sig:.4f}</b>
                （单次测量仪器不确定度 1σ = {sigma_ssa_brc:.4f}，<b>SNR_SSA = {snr_ssa:.2f}</b>）；
                双波长 <b>|ΔAAE| = {delta_aae_sig:.3f}</b>（单状态 PAS 1σ = {sigma_aae_single:.3f}，<b>SNR_AAE = {snr_aae:.2f}</b>），
                光学信号显著高于台架合成测量噪声。
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="diag-bad">
                <b>🚨 诊断结论：信号被仪器噪声淹没，建议调整包覆比 / 粒径或提升台架精度！</b><br>
                当前工况下 <b>|ΔSSA| = {delta_ssa_sig:.4f}</b>（仪器 1σ = {sigma_ssa_brc:.4f}，<b>SNR_SSA = {snr_ssa:.2f}</b>），
                <b>|ΔAAE| = {delta_aae_sig:.3f}</b>（PAS 1σ = {sigma_aae_single:.3f}，<b>SNR_AAE = {snr_aae:.2f}</b>）。
                最高信噪比仅 {best_snr:.2f} (&lt; 1.5)，建议<b>增大包覆比 R_sc</b>（如 1.6~2.2）、<b>选择中位核径 100~160 nm</b> 或延长积分时间降低 PAS 噪声。
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------- 功能 2：AAE 算法避坑对比（双波长比值法 vs 三波长对数线性拟合法） ----------------
    wav_tri = np.array([w1_lab, w3_effective, w2_lab], dtype=float)
    cabs_tri_brc = np.array([p1["brc"]["C_abs"], p3["brc"]["C_abs"], p2["brc"]["C_abs"]], dtype=float)
    cabs_tri_clr = np.array([p1["clr"]["C_abs"], p3["clr"]["C_abs"], p2["clr"]["C_abs"]], dtype=float)

    aae_3w_brc, intercept_brc, r2_3w_brc = calc_aae_ols(wav_tri, cabs_tri_brc)
    aae_3w_clr, intercept_clr, r2_3w_clr = calc_aae_ols(wav_tri, cabs_tri_clr)
    aae_method_diff_brc = aae_3w_brc - aae_2w_brc

    aae_13_brc = calc_aae_pair(p1["brc"]["C_abs"], p3["brc"]["C_abs"], w1_lab, w3_effective)
    aae_32_brc = calc_aae_pair(p3["brc"]["C_abs"], p2["brc"]["C_abs"], w3_effective, w2_lab)

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        render_kpi_card(
            f"双波长比值法 AAE ({int(w1_lab)}/{int(w2_lab)})",
            f"{aae_2w_brc:.3f}",
            f"透明壳基准 AAE_2λ = {aae_2w_clr:.3f}",
            "blue",
        )
    with f2:
        tag_w3 = f"{int(w1_lab)}/{int(w3_effective)}/{int(w2_lab)}"
        render_kpi_card(
            f"三波长对数线性拟合 AAE ({tag_w3})",
            f"{aae_3w_brc:.3f}",
            f"OLS 拟合优度 R² = {r2_3w_brc:.4f} (Clear: {aae_3w_clr:.3f})",
            "purple",
        )
    with f3:
        render_kpi_card(
            "方法学偏差 (三波长 - 双波长)",
            f"{aae_method_diff_brc:+.4f}",
            f"分段斜率: AAE({int(w1_lab)}/{int(w3_effective)})={aae_13_brc:.2f}, AAE({int(w3_effective)}/{int(w2_lab)})={aae_32_brc:.2f}",
            "amber",
        )
    with f4:
        render_kpi_card(
            "最高通道信噪比 max(SNR)",
            f"{best_snr:.2f} σ",
            f"SNR_SSA = {snr_ssa:.2f} ｜ SNR_AAE = {snr_aae:.2f}",
            "green" if best_snr >= 1.5 else "red",
        )

    col_l4, col_r4 = st.columns(2)
    with col_l4:
        fig4_l = go.Figure()
        metrics_names = [f"|ΔSSA| @ {int(w1_lab)} nm", f"|ΔAAE| ({int(w1_lab)}/{int(w2_lab)})"]
        sig_vals = [delta_ssa_sig, delta_aae_sig]
        err_1sigma = [sigma_ssa_brc, sigma_aae_single]
        err_diff = [sigma_delta_ssa, sigma_delta_aae]

        fig4_l.add_trace(
            go.Bar(
                x=metrics_names,
                y=sig_vals,
                name="棕碳 vs 透明壳真实物理差分信号",
                marker_color="#3FB950" if best_snr >= 1.5 else "#FF4B4B",
                text=[f"{v:.4f}" for v in sig_vals],
                textposition="outside",
            )
        )
        fig4_l.add_trace(
            go.Bar(
                x=metrics_names,
                y=err_1sigma,
                name="单状态仪器合成不确定度 (1σ)",
                marker_color="#58A6FF",
                text=[f"{v:.4f}" for v in err_1sigma],
                textposition="outside",
            )
        )
        fig4_l.add_trace(
            go.Bar(
                x=metrics_names,
                y=err_diff,
                name="双工况差分测量极限误差 (√2·1σ)",
                marker_color="#D29922",
                text=[f"{v:.4f}" for v in err_diff],
                textposition="outside",
            )
        )
        ymax_bar = max(max(sig_vals), max(err_diff)) * 1.28
        apply_dark_plotly_layout(fig4_l, "实验信号幅度 vs PAS-CRD 仪器不确定度对比", height=440)
        fig4_l.update_layout(barmode="group")
        fig4_l.update_yaxes(title_text="无量纲幅度 (ΔSSA 或 ΔAAE)", range=[0, ymax_bar])
        st.plotly_chart(fig4_l, width="stretch")

    with col_r4:
        fig4_r = go.Figure()
        fig4_r.add_trace(
            go.Scatter(
                x=df_lab_spec["wavelength_nm"],
                y=df_lab_spec["C_abs_BrC_nm2"],
                name="BrC 包覆真实吸收谱 C_abs(λ)",
                line=dict(color="#FF4B4B", width=2.6),
            )
        )
        # 绘制双波长幂律连线与三波长 OLS 回归幂律线
        w_fit = np.linspace(min(w1_lab, 370.0), max(w2_lab, 760.0), 100)
        c_2w_line = p1["brc"]["C_abs"] * ((w_fit / w1_lab) ** (-aae_2w_brc))
        c_3w_line = np.exp(intercept_brc - aae_3w_brc * np.log(w_fit))

        fig4_r.add_trace(
            go.Scatter(
                x=w_fit,
                y=c_2w_line,
                name=f"双波长幂律外推 (AAE_2λ = {aae_2w_brc:.3f})",
                line=dict(color="#58A6FF", width=2.0, dash="dash"),
            )
        )
        fig4_r.add_trace(
            go.Scatter(
                x=w_fit,
                y=c_3w_line,
                name=f"三波长 OLS 对数线性拟合 (AAE_3λ = {aae_3w_brc:.3f})",
                line=dict(color="#BC8CFF", width=2.1, dash="dot"),
            )
        )
        fig4_r.add_trace(
            go.Scatter(
                x=wav_tri,
                y=cabs_tri_brc,
                mode="markers+text",
                marker=dict(size=11, color="#FFD700", symbol="diamond", line=dict(width=1.5, color="#0E1117")),
                text=[f"{int(w)} nm" for w in wav_tri],
                textposition="top center",
                name="台架激光采样波长",
            )
        )
        apply_dark_plotly_layout(
            fig4_r,
            "论文 4.5.4 节避坑演示：对数坐标下谱曲率导致的双波长 vs 三波长 AAE 差异",
            height=440,
        )
        fig4_r.update_xaxes(title_text="波长 λ (nm)", type="log")
        fig4_r.update_yaxes(title_text="系综吸收截面 C_abs (nm², 对数轴)", type="log")
        st.plotly_chart(fig4_r, width="stretch")

    # ---------------- 功能 3：一键导出当前模拟工况汇总与光谱表 ----------------
    export_df = df_lab_spec.copy()
    export_df["D_core_nm"] = dc_lab
    export_df["R_sc"] = rsc_lab
    export_df["GSD"] = gsd_lab
    export_df["k_BrC_405_input"] = k405_lab
    export_df["PAS_rel_err_pct"] = pas_err_pct
    export_df["CRD_rel_err_pct"] = crd_err_pct
    export_df["AAE_2wav_BrC"] = aae_2w_brc
    export_df["AAE_3wav_OLS_BrC"] = aae_3w_brc
    export_df["AAE_method_bias"] = aae_method_diff_brc
    export_df["SNR_SSA_w1"] = snr_ssa
    export_df["SNR_AAE_12"] = snr_aae

    st.download_button(
        "📥 一键导出当前 PAS-CRD 模拟工况与全光谱诊断表 (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"PAS_CRD_plan_Dc{int(dc_lab)}_Rsc{rsc_lab:.2f}_GSD{gsd_lab}.csv",
        mime="text/csv",
        width="stretch",
    )
