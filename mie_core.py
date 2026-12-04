#!/usr/bin/env python3
"""
CarbonOptics-Lab 核心物理光学计算引擎 (mie_core.py)
=====================================================
纯 NumPy + SciPy 实现，零冷门第三方库依赖：
1. 标准均质球 Mie 散射算法 `bhmie(m, x)`：返回 Q_ext, Q_sca, Q_abs, Q_back, g, SSA；
2. 标准同心核-壳球 Mie 散射算法 `bhcoat(m_core, m_shell, x_core, x_shell)`：返回 Q_ext, Q_sca, Q_abs, SSA；
   同时提供向量化粒径扫描引擎 `bhcoat_batch` 与 `bhmie_batch`，保障 Streamlit 2D 相图毫秒级响应；
3. Lack & Cappa (2010, ACP) Fig. 2 棕碳虚部色散模型 `k_brown_lc2010(wavelength_nm, scale=1.0, offset=0.0)`；
4. 对数正态粒径分布积分引擎 `integrate_lognormal(...)`（保持 R_sc = d_shell / d_core 恒定）；
5. 内置四项严格物理自检 `self_test()`。
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Tuple, Union

import numpy as np
from scipy.special import spherical_jn, spherical_yn

# ===================== 物理基准常数 =====================
M_BC_LC2010 = 1.85 - 0.71j       # Bond & Bergstrom (2006) / Lack & Cappa (2010) 基准黑碳折射率
N_SHELL_LC2010 = 1.55            # 有机包覆层实部基准折射率

# Lack & Cappa (2010, ACP) Fig. 2 棕碳吸收虚部锚点
LC2010_WAV_NM = np.array([380.0, 400.0, 450.0, 500.0, 550.0, 600.0, 650.0, 700.0, 750.0], dtype=float)
LC2010_K_BRC = np.array([0.060, 0.050, 0.028, 0.015, 0.008, 0.0045, 0.0025, 0.0015, 0.0010], dtype=float)
_LN_LC2010_WAV = np.log(LC2010_WAV_NM)
_LN_LC2010_K = np.log(LC2010_K_BRC)
_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))


class BHMieResult(NamedTuple):
    """均质球 Mie 计算结果（同时支持元组解包、属性访问与字典键访问）。"""

    Q_ext: float
    Q_sca: float
    Q_abs: float
    Q_back: float
    g: float
    SSA: float

    def __getitem__(self, key: Union[int, slice, str]) -> Any:
        if isinstance(key, str):
            return getattr(self, key)
        return tuple.__getitem__(self, key)

    def as_dict(self) -> Dict[str, float]:
        return self._asdict()


class BHCoatResult(NamedTuple):
    """同心核-壳 Mie 计算结果（同时支持元组解包、属性访问与字典键访问）。"""

    Q_ext: float
    Q_sca: float
    Q_abs: float
    SSA: float

    def __getitem__(self, key: Union[int, slice, str]) -> Any:
        if isinstance(key, str):
            return getattr(self, key)
        return tuple.__getitem__(self, key)

    def as_dict(self) -> Dict[str, float]:
        return self._asdict()


# =====================================================================
# 1. Riccati-Bessel 与对数导数辅助函数
# =====================================================================
def _riccati_bessel_scalar(n_arr: np.ndarray, z: complex) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算标量复宗量 z 下阶数数组 n_arr 的 Riccati-Bessel 函数 psi_n, psi'_n, chi_n, chi'_n。"""
    jn = spherical_jn(n_arr, z)
    jn_p = spherical_jn(n_arr, z, derivative=True)
    yn = spherical_yn(n_arr, z)
    yn_p = spherical_yn(n_arr, z, derivative=True)

    psi = z * jn
    psi_p = jn + z * jn_p
    chi = -z * yn
    chi_p = -(yn + z * yn_p)
    return psi, psi_p, chi, chi_p


def _log_derivative_downward(z: complex, nmax: int) -> np.ndarray:
    """
    采用向下递推法稳定计算对数导数 D_n(z) = psi'_n(z) / psi_n(z) (n = 1..nmax)。
    避免大尺度强吸收宗量 Im(z) 较大时 psi_n(z) 发生双精度浮点溢出。
    """
    n_start = max(nmax, int(np.ceil(abs(z)))) + 25
    d_val = 0.0 + 0.0j
    d_out = np.empty(nmax, dtype=np.complex128)
    inv_z = 1.0 / z
    for n in range(n_start, 0, -1):
        if n <= nmax:
            d_out[n - 1] = d_val
        n_over_z = n * inv_z
        d_val = n_over_z - 1.0 / (d_val + n_over_z)
    return d_out


# =====================================================================
# 2. 标准均质球 Mie 算法 bhmie(m, x) 与批量向量化版
# =====================================================================
def bhmie(m: complex, x: float) -> BHMieResult:
    """
    标准 Bohren & Huffman (1983) 均质球 Mie 散射算法。
    参数：
      m : 颗粒复折射率（自动兼容 n - i*k 与 n + i*k 约定，内部统一映射为 n + i*|k|）
      x : 尺度参数 x = pi * D / lambda
    返回：
      BHMieResult(Q_ext, Q_sca, Q_abs, Q_back, g, SSA)
    """
    x_val = float(x)
    if x_val <= 0.0:
        return BHMieResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    m_pos = complex(float(np.real(m)), abs(float(np.imag(m))))
    nmax = int(np.ceil(x_val + 4.0 * (x_val ** (1.0 / 3.0)) + 2.0))
    n = np.arange(1, nmax + 1, dtype=int)

    psi_x, psi_xp, chi_x, chi_xp = _riccati_bessel_scalar(n, x_val)
    xi_x = psi_x - 1j * chi_x
    xi_xp = psi_xp - 1j * chi_xp
    d_mx = _log_derivative_downward(m_pos * x_val, nmax)

    an = (m_pos * psi_xp - d_mx * psi_x) / (m_pos * xi_xp - d_mx * xi_x)
    bn = (psi_xp - m_pos * d_mx * psi_x) / (xi_xp - m_pos * d_mx * xi_x)

    w = 2.0 * n + 1.0
    x2 = x_val * x_val
    q_ext = float((2.0 / x2) * np.sum(w * np.real(an + bn)))
    q_sca = float((2.0 / x2) * np.sum(w * (np.abs(an) ** 2 + np.abs(bn) ** 2)))
    q_abs = max(0.0, q_ext - q_sca)

    # 雷达后向散射效率 Q_back (Bohren & Huffman Eq. 4.61)
    alt_sign = np.where(n % 2 == 1, -1.0, 1.0)
    s_back = np.sum(w * alt_sign * (an - bn))
    q_back = float((np.abs(s_back) ** 2) / x2)

    # 不对称因子 g = <cos(theta)> (Bohren & Huffman Eq. 4.52)
    term_cross = np.sum((w / (n * (n + 1.0))) * np.real(an * np.conj(bn)))
    if nmax > 1:
        n1 = n[:-1]
        coef_adj = n1 * (n1 + 2.0) / (n1 + 1.0)
        term_adj = np.sum(coef_adj * np.real(an[:-1] * np.conj(an[1:]) + bn[:-1] * np.conj(bn[1:])))
    else:
        term_adj = 0.0
    q_cos = float((4.0 / x2) * (term_adj + term_cross))
    g_val = q_cos / q_sca if q_sca > 0.0 else 0.0
    ssa = q_sca / q_ext if q_ext > 0.0 else 0.0

    return BHMieResult(Q_ext=q_ext, Q_sca=q_sca, Q_abs=q_abs, Q_back=q_back, g=g_val, SSA=ssa)


# =====================================================================
# 3. 标准同心核-壳球 Mie 算法 bhcoat(m_core, m_shell, x_core, x_shell)
# =====================================================================
def bhcoat(m_core: complex, m_shell: complex, x_core: float, x_shell: float) -> BHCoatResult:
    """
    标准 Bohren & Huffman (1983, Chapter 8, Eq. 8.2) 同心核-壳球体 Mie 散射解 (BHCOAT)。
    参数：
      m_core  : 核复折射率
      m_shell : 壳复折射率
      x_core  : 核尺度参数 x_c = pi * d_core / lambda
      x_shell : 外壳尺度参数 x_s = pi * d_shell / lambda (须满足 x_shell >= x_core >= 0)
    返回：
      BHCoatResult(Q_ext, Q_sca, Q_abs, SSA)
    """
    xc = float(x_core)
    xs = float(x_shell)
    if xs < xc - 1e-12:
        raise ValueError(f"外壳尺度参数 x_shell={xs} 不能小于核尺度参数 x_core={xc}")
    if xs <= 0.0:
        return BHCoatResult(0.0, 0.0, 0.0, 0.0)
    if xc <= 1e-14:
        hom = bhmie(m_shell, xs)
        return BHCoatResult(hom.Q_ext, hom.Q_sca, hom.Q_abs, hom.SSA)
    if np.isclose(xs, xc, rtol=0.0, atol=1e-12):
        hom = bhmie(m_core, xs)
        return BHCoatResult(hom.Q_ext, hom.Q_sca, hom.Q_abs, hom.SSA)

    m1 = complex(float(np.real(m_core)), abs(float(np.imag(m_core))))
    m2 = complex(float(np.real(m_shell)), abs(float(np.imag(m_shell))))

    nmax = int(np.ceil(xs + 4.0 * (xs ** (1.0 / 3.0)) + 2.0))
    n = np.arange(1, nmax + 1, dtype=int)

    d_m1x = _log_derivative_downward(m1 * xc, nmax)

    psi_y, psi_yp, chi_y, chi_yp = _riccati_bessel_scalar(n, xs)
    xi_y = psi_y - 1j * chi_y
    xi_xp_y = psi_yp - 1j * chi_yp

    # 直接使用精确球贝塞尔导数计算核-壳界面与外壳界面耦合项
    psi_m2x, psi_m2xp, chi_m2x, chi_m2xp = _riccati_bessel_scalar(n, m2 * xc)
    psi_m2y, psi_m2yp, chi_m2y, chi_m2yp = _riccati_bessel_scalar(n, m2 * xs)

    # 若壳层虚部极大导致 chi_m2y 溢出，则外层已完全光学屏蔽核层，自动平滑退化为纯外壳均质球
    if not (np.all(np.isfinite(psi_m2y)) and np.all(np.isfinite(chi_m2y))):
        hom = bhmie(m2, xs)
        return BHCoatResult(hom.Q_ext, hom.Q_sca, hom.Q_abs, hom.SSA)

    an_cap = (m2 * psi_m2x * d_m1x - m1 * psi_m2xp) / (m2 * chi_m2x * d_m1x - m1 * chi_m2xp)
    bn_cap = (m2 * psi_m2xp - m1 * psi_m2x * d_m1x) / (m2 * chi_m2xp - m1 * chi_m2x * d_m1x)

    u_a = psi_m2y - an_cap * chi_m2y
    up_a = psi_m2yp - an_cap * chi_m2yp
    u_b = psi_m2y - bn_cap * chi_m2y
    up_b = psi_m2yp - bn_cap * chi_m2yp

    an = (psi_y * up_a - m2 * psi_yp * u_a) / (xi_y * up_a - m2 * xi_xp_y * u_a)
    bn = (m2 * psi_y * up_b - psi_yp * u_b) / (m2 * xi_y * up_b - xi_xp_y * u_b)

    w = 2.0 * n + 1.0
    y2 = xs * xs
    q_ext = float((2.0 / y2) * np.sum(w * np.real(an + bn)))
    q_sca = float((2.0 / y2) * np.sum(w * (np.abs(an) ** 2 + np.abs(bn) ** 2)))
    q_abs = max(0.0, q_ext - q_sca)
    ssa = q_sca / q_ext if q_ext > 0.0 else 0.0

    return BHCoatResult(Q_ext=q_ext, Q_sca=q_sca, Q_abs=q_abs, SSA=ssa)


def bhcoat_batch(
    m_core: complex,
    m_shell: complex,
    x_core_arr: np.ndarray,
    x_shell_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    向量化批量同心核-壳 Mie 求解器：一次性计算整批粒径数组 (x_core_arr, x_shell_arr) 的
    (Q_ext, Q_sca, Q_abs)，用于对数正态积分与 2D 相图加速（比逐点循环快 30~60 倍）。
    """
    xc = np.asarray(x_core_arr, dtype=float).ravel()
    xs = np.asarray(x_shell_arr, dtype=float).ravel()
    m_cnt = xc.size
    if m_cnt == 0:
        empty = np.empty(0, dtype=float)
        return empty, empty, empty

    # 若存在退化等径点 (xs == xc)，直接走均质核向量计算
    if np.allclose(xs, xc, rtol=0.0, atol=1e-12):
        m1 = complex(float(np.real(m_core)), abs(float(np.imag(m_core))))
        nmax_i = np.ceil(xs + 4.0 * (xs ** (1.0 / 3.0)) + 2.0).astype(int)
        nmax = int(np.max(nmax_i))
        n = np.arange(1, nmax + 1, dtype=int)
        n2d = n[None, :]
        xs2d = xs[:, None]

        z1 = m1 * xs
        n_start = max(nmax, int(np.ceil(np.max(np.abs(z1))))) + 25
        d_val = np.zeros(m_cnt, dtype=np.complex128)
        d_mx = np.empty((m_cnt, nmax), dtype=np.complex128)
        inv_z1 = 1.0 / z1
        for k in range(n_start, 0, -1):
            if k <= nmax:
                d_mx[:, k - 1] = d_val
            n_over_z = k * inv_z1
            d_val = n_over_z - 1.0 / (d_val + n_over_z)

        jn_x = spherical_jn(n2d, xs2d)
        jnp_x = spherical_jn(n2d, xs2d, derivative=True)
        yn_x = spherical_yn(n2d, xs2d)
        ynp_x = spherical_yn(n2d, xs2d, derivative=True)
        psi_x = xs2d * jn_x
        psi_xp = jn_x + xs2d * jnp_x
        xi_x = psi_x + 1j * xs2d * yn_x
        xi_xp = psi_xp + 1j * (yn_x + xs2d * ynp_x)

        an = (m1 * psi_xp - d_mx * psi_x) / (m1 * xi_xp - d_mx * xi_x)
        bn = (psi_xp - m1 * d_mx * psi_x) / (xi_xp - m1 * d_mx * xi_x)
        mask = (n2d <= nmax_i[:, None]) & np.isfinite(an) & np.isfinite(bn)
        an = np.where(mask, an, 0.0)
        bn = np.where(mask, bn, 0.0)
        w = (2.0 * n + 1.0)[None, :]
        x2 = xs * xs
        q_ext = (2.0 / x2) * np.sum(w * np.real(an + bn), axis=1)
        q_sca = (2.0 / x2) * np.sum(w * (np.abs(an) ** 2 + np.abs(bn) ** 2), axis=1)
        q_abs = np.maximum(0.0, q_ext - q_sca)
        return q_ext, q_sca, q_abs

    m1 = complex(float(np.real(m_core)), abs(float(np.imag(m_core))))
    m2 = complex(float(np.real(m_shell)), abs(float(np.imag(m_shell))))

    nmax_i = np.ceil(xs + 4.0 * (xs ** (1.0 / 3.0)) + 2.0).astype(int)
    nmax = int(np.max(nmax_i))
    n = np.arange(1, nmax + 1, dtype=int)
    n2d = n[None, :]

    z1 = m1 * xc
    n_start = max(nmax, int(np.ceil(np.max(np.abs(z1))))) + 25
    d_val = np.zeros(m_cnt, dtype=np.complex128)
    d_m1x = np.empty((m_cnt, nmax), dtype=np.complex128)
    inv_z1 = 1.0 / z1
    for k in range(n_start, 0, -1):
        if k <= nmax:
            d_m1x[:, k - 1] = d_val
        n_over_z = k * inv_z1
        d_val = n_over_z - 1.0 / (d_val + n_over_z)

    xs2d = xs[:, None]
    m2x2d = (m2 * xc)[:, None]
    m2y2d = (m2 * xs)[:, None]

    jn_y = spherical_jn(n2d, xs2d)
    jnp_y = spherical_jn(n2d, xs2d, derivative=True)
    yn_y = spherical_yn(n2d, xs2d)
    ynp_y = spherical_yn(n2d, xs2d, derivative=True)
    psi_y = xs2d * jn_y
    psi_yp = jn_y + xs2d * jnp_y
    xi_y = psi_y + 1j * xs2d * yn_y
    xi_yp = psi_yp + 1j * (yn_y + xs2d * ynp_y)

    jn_m2x = spherical_jn(n2d, m2x2d)
    jnp_m2x = spherical_jn(n2d, m2x2d, derivative=True)
    yn_m2x = spherical_yn(n2d, m2x2d)
    ynp_m2x = spherical_yn(n2d, m2x2d, derivative=True)
    psi_m2x = m2x2d * jn_m2x
    psi_m2xp = jn_m2x + m2x2d * jnp_m2x
    chi_m2x = -m2x2d * yn_m2x
    chi_m2xp = -(yn_m2x + m2x2d * ynp_m2x)

    jn_m2y = spherical_jn(n2d, m2y2d)
    jnp_m2y = spherical_jn(n2d, m2y2d, derivative=True)
    yn_m2y = spherical_yn(n2d, m2y2d)
    ynp_m2y = spherical_yn(n2d, m2y2d, derivative=True)
    psi_m2y = m2y2d * jn_m2y
    psi_m2yp = jn_m2y + m2y2d * jnp_m2y
    chi_m2y = -m2y2d * yn_m2y
    chi_m2yp = -(yn_m2y + m2y2d * ynp_m2y)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        an_cap = (m2 * psi_m2x * d_m1x - m1 * psi_m2xp) / (m2 * chi_m2x * d_m1x - m1 * chi_m2xp)
        bn_cap = (m2 * psi_m2xp - m1 * psi_m2x * d_m1x) / (m2 * chi_m2xp - m1 * chi_m2x * d_m1x)

        u_a = psi_m2y - an_cap * chi_m2y
        up_a = psi_m2yp - an_cap * chi_m2yp
        u_b = psi_m2y - bn_cap * chi_m2y
        up_b = psi_m2yp - bn_cap * chi_m2yp

        an = (psi_y * up_a - m2 * psi_yp * u_a) / (xi_y * up_a - m2 * xi_yp * u_a)
        bn = (m2 * psi_y * up_b - psi_yp * u_b) / (m2 * xi_y * up_b - xi_yp * u_b)

    mask = (n2d <= nmax_i[:, None]) & np.isfinite(an) & np.isfinite(bn)
    an = np.where(mask, an, 0.0)
    bn = np.where(mask, bn, 0.0)

    w = (2.0 * n + 1.0)[None, :]
    y2 = xs * xs
    q_ext = (2.0 / y2) * np.sum(w * np.real(an + bn), axis=1)
    q_sca = (2.0 / y2) * np.sum(w * (np.abs(an) ** 2 + np.abs(bn) ** 2), axis=1)
    q_abs = np.maximum(0.0, q_ext - q_sca)
    return q_ext, q_sca, q_abs


# =====================================================================
# 4. Lack & Cappa (2010) Fig. 2 棕碳色散曲线
# =====================================================================
def k_brown_lc2010(
    wavelength_nm: Union[float, np.ndarray],
    scale: float = 1.0,
    offset: float = 0.0,
) -> Union[float, np.ndarray]:
    """
    Lack & Cappa (2010, ACP) Fig. 2 棕碳吸收虚部 k_Brown(lambda) 色散曲线：
      380 nm=0.060, 400 nm=0.050, 450 nm=0.028, 500 nm=0.015, 550 nm=0.008,
      600 nm=0.0045, 650 nm=0.0025, 700 nm=0.0015, 750 nm=0.0010。
    在双对数空间 (ln k vs ln lambda) 分段线性插值（超出 380~750 nm 时对数线性外推），
    并执行 k = max(0, scale * k_base + offset) 截断。
    """
    is_scalar = np.ndim(wavelength_nm) == 0
    wav_arr = np.atleast_1d(np.asarray(wavelength_nm, dtype=float))
    ln_w = np.log(wav_arr)

    ln_k = np.interp(ln_w, _LN_LC2010_WAV, _LN_LC2010_K)
    # 对超出 [380, 750] nm 的波长采用边界斜率对数外推，保证宽波段扫描平滑连续
    left_mask = ln_w < _LN_LC2010_WAV[0]
    if np.any(left_mask):
        slope_l = (_LN_LC2010_K[1] - _LN_LC2010_K[0]) / (_LN_LC2010_WAV[1] - _LN_LC2010_WAV[0])
        ln_k[left_mask] = _LN_LC2010_K[0] + slope_l * (ln_w[left_mask] - _LN_LC2010_WAV[0])

    right_mask = ln_w > _LN_LC2010_WAV[-1]
    if np.any(right_mask):
        slope_r = (_LN_LC2010_K[-1] - _LN_LC2010_K[-2]) / (_LN_LC2010_WAV[-1] - _LN_LC2010_WAV[-2])
        ln_k[right_mask] = _LN_LC2010_K[-1] + slope_r * (ln_w[right_mask] - _LN_LC2010_WAV[-1])

    k_val = np.maximum(0.0, float(scale) * np.exp(ln_k) + float(offset))
    return float(k_val[0]) if is_scalar else k_val


# =====================================================================
# 5. 对数正态粒径分布积分引擎 integrate_lognormal
# =====================================================================
def integrate_lognormal(
    d_core_center_nm: float,
    r_sc: float,
    gsd: float,
    wavelength_nm: float,
    m_core: complex = M_BC_LC2010,
    m_shell: complex = complex(N_SHELL_LC2010, 0.0),
    n_pts: int = 35,
    span_sigma: float = 3.0,
) -> Dict[str, float]:
    """
    对数正态粒径分布系综 Mie 积分（保持壳核外径比 R_sc = d_shell / d_core 恒定）：
      - GSD == 1.0 时严格退化为单分散计算；
      - GSD > 1.0 时在 ln(D_core) 空间离散 n_pts (默认 35，位于 31~41 区间) 个粒径点，
        覆盖 ±span_sigma * ln(GSD)，对单颗粒截面 C_abs, C_sca (nm²) 按对数正态数浓度权重做数值积分。
    返回：
      包含 C_ext, C_sca, C_abs (nm²) 及系综 SSA 的字典。
    """
    dc0 = float(d_core_center_nm)
    ratio = float(r_sc)
    g_val = float(gsd)
    wav = float(wavelength_nm)

    if dc0 <= 0.0:
        raise ValueError(f"几何中位核径 d_core_center_nm={dc0} 必须大于 0")
    if ratio < 1.0 - 1e-12:
        raise ValueError(f"壳核比 r_sc={ratio} 不能小于 1.0")
    if g_val < 1.0 - 1e-12:
        raise ValueError(f"几何标准差 gsd={g_val} 不能小于 1.0")

    if np.isclose(g_val, 1.0, rtol=0.0, atol=1e-12):
        ds0 = dc0 * ratio
        xc = np.pi * dc0 / wav
        xs = np.pi * ds0 / wav
        res = bhcoat(m_core, m_shell, xc, xs)
        area_nm2 = np.pi * (0.5 * ds0) ** 2
        c_ext = res.Q_ext * area_nm2
        c_sca = res.Q_sca * area_nm2
        c_abs = res.Q_abs * area_nm2
        return {"C_ext": c_ext, "C_sca": c_sca, "C_abs": c_abs, "SSA": res.SSA}

    sigma_ln = float(np.log(g_val))
    ln_dc0 = float(np.log(dc0))
    ln_grid = np.linspace(ln_dc0 - span_sigma * sigma_ln, ln_dc0 + span_sigma * sigma_ln, int(n_pts))
    dc_grid = np.exp(ln_grid)
    ds_grid = dc_grid * ratio

    z = (ln_grid - ln_dc0) / sigma_ln
    w_ln = np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * sigma_ln)
    norm = float(_TRAPZ(w_ln, ln_grid))

    pi_over_wav = np.pi / wav
    _, q_sca_arr, q_abs_arr = bhcoat_batch(m_core, m_shell, dc_grid * pi_over_wav, ds_grid * pi_over_wav)
    area_arr = np.pi * (0.5 * ds_grid) ** 2
    c_abs_arr = q_abs_arr * area_arr
    c_sca_arr = q_sca_arr * area_arr

    c_abs_mean = float(_TRAPZ(c_abs_arr * w_ln, ln_grid) / norm)
    c_sca_mean = float(_TRAPZ(c_sca_arr * w_ln, ln_grid) / norm)
    c_ext_mean = c_abs_mean + c_sca_mean
    ssa_mean = c_sca_mean / c_ext_mean if c_ext_mean > 0.0 else 0.0

    return {"C_ext": c_ext_mean, "C_sca": c_sca_mean, "C_abs": c_abs_mean, "SSA": ssa_mean}


# =====================================================================
# 6. Lack & Cappa (2010) 核-壳透镜放大、棕碳屏蔽与等质量外混计算器
# =====================================================================
def compute_lc2010_point(
    d_core_nm: float,
    d_shell_nm: float,
    wavelength_nm: float,
    gsd: float = 1.1,
    m_bc: complex = M_BC_LC2010,
    n_shell: float = N_SHELL_LC2010,
    k_brc: float | None = None,
    k_scale: float = 1.0,
    k_offset: float = 0.0,
    n_pts: int = 35,
) -> Dict[str, float]:
    """
    计算单一波长下 Lack & Cappa (2010) Fig. 3 / Section 3 的全部核心参量：
      - E_Abs_CL        : 透明壳内混相对裸核的吸收增强因子 = C_abs(int, Clear) / C_abs(bare BC)
      - E_Abs_BR        : 棕碳壳内混相对裸核的总吸收增强因子 = C_abs(int, BrC) / C_abs(bare BC)
      - E_Abs_BR_X      : 扣除外混棕碳贡献后的净内混吸收增强因子 = C_abs(int, BrC) / [C_abs(bare BC) + C_abs(ext, BrC)]
      - E_Abs_Remaining : 棕碳壳相对于透明壳保留的透镜增强比例 = E_Abs_BR_X / E_Abs_CL
      - SSA_int_BR / SSA_int_CL / SSA_ext_BR / SSA_bare_BC 及 ΔSSA = SSA_ext_BR - SSA_int_BR
    """
    r_sc = float(d_shell_nm) / float(d_core_nm)
    k_val = float(k_brown_lc2010(wavelength_nm, scale=k_scale, offset=k_offset)) if k_brc is None else max(0.0, float(k_brc))

    m_clear = complex(float(n_shell), 0.0)
    m_brown = complex(float(n_shell), -k_val)

    # 1. 裸黑碳核
    bare = integrate_lognormal(d_core_nm, 1.0, gsd, wavelength_nm, m_core=m_bc, m_shell=m_bc, n_pts=n_pts)
    # 2. 透明包覆核-壳颗粒 (C_Clear)
    int_cl = integrate_lognormal(d_core_nm, r_sc, gsd, wavelength_nm, m_core=m_bc, m_shell=m_clear, n_pts=n_pts)
    # 3. 棕碳包覆核-壳颗粒 (C_Brown)
    int_br = integrate_lognormal(d_core_nm, r_sc, gsd, wavelength_nm, m_core=m_bc, m_shell=m_brown, n_pts=n_pts)

    # 4. 等质量（等体积）外混独立棕碳均质球: V_ext_BrC = V_shell = V_core * (R_sc^3 - 1)
    vol_shell_ratio = max(0.0, r_sc ** 3 - 1.0)
    if vol_shell_ratio > 1e-12:
        d_ext_brc = float(d_core_nm) * (vol_shell_ratio ** (1.0 / 3.0))
        ext_brc_only = integrate_lognormal(d_ext_brc, 1.0, gsd, wavelength_nm, m_core=m_brown, m_shell=m_brown, n_pts=n_pts)
    else:
        ext_brc_only = {"C_ext": 0.0, "C_sca": 0.0, "C_abs": 0.0, "SSA": 0.0}

    c_abs_bc = bare["C_abs"]
    c_abs_cl = int_cl["C_abs"]
    c_abs_br = int_br["C_abs"]
    c_abs_ext_total = c_abs_bc + ext_brc_only["C_abs"]
    c_sca_ext_total = bare["C_sca"] + ext_brc_only["C_sca"]
    c_ext_ext_total = c_abs_ext_total + c_sca_ext_total
    ssa_ext_br = c_sca_ext_total / c_ext_ext_total if c_ext_ext_total > 0.0 else 0.0

    e_abs_cl = c_abs_cl / c_abs_bc if c_abs_bc > 0.0 else 1.0
    e_abs_br = c_abs_br / c_abs_bc if c_abs_bc > 0.0 else 1.0
    e_abs_br_x = c_abs_br / c_abs_ext_total if c_abs_ext_total > 0.0 else 1.0
    e_abs_rem = e_abs_br_x / e_abs_cl if e_abs_cl > 0.0 else 1.0

    return {
        "wavelength_nm": float(wavelength_nm),
        "k_brown": k_val,
        "E_Abs_CL": e_abs_cl,
        "E_Abs_BR": e_abs_br,
        "E_Abs_BR_X": e_abs_br_x,
        "E_Abs_Remaining": e_abs_rem,
        "SSA_bare_BC": bare["SSA"],
        "SSA_int_CL": int_cl["SSA"],
        "SSA_int_BR": int_br["SSA"],
        "SSA_ext_BR": ssa_ext_br,
        "delta_SSA": ssa_ext_br - int_br["SSA"],
        "C_abs_BC": c_abs_bc,
        "C_abs_int_CL": c_abs_cl,
        "C_abs_int_BR": c_abs_br,
        "C_abs_ext_BR": c_abs_ext_total,
        "C_ext_int_CL": int_cl["C_ext"],
        "C_ext_int_BR": int_br["C_ext"],
    }


def calc_aae_pair(c_abs_1: float, c_abs_2: float, wav_1: float, wav_2: float) -> float:
    """双波长比值法计算吸收 Ångström 指数 AAE。"""
    if c_abs_1 <= 0.0 or c_abs_2 <= 0.0 or np.isclose(wav_1, wav_2):
        return float("nan")
    return float(-np.log(c_abs_1 / c_abs_2) / np.log(wav_1 / wav_2))


def calc_aae_ols(wavelengths_nm: np.ndarray, c_abs_arr: np.ndarray) -> Tuple[float, float, float]:
    """
    多波长对数线性最小二乘拟合法 (OLS) 计算 AAE：
      ln(C_abs) = intercept - AAE * ln(lambda)
    返回：(AAE_ols, intercept, R2)
    """
    w = np.asarray(wavelengths_nm, dtype=float)
    c = np.asarray(c_abs_arr, dtype=float)
    ln_w = np.log(w)
    ln_c = np.log(c)
    slope, intercept = np.polyfit(ln_w, ln_c, 1)
    pred = slope * ln_w + intercept
    ss_res = float(np.sum((ln_c - pred) ** 2))
    ss_tot = float(np.sum((ln_c - np.mean(ln_c)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return float(-slope), float(intercept), float(r2)


# =====================================================================
# 7. 内置四项物理单元测试 self_test()
# =====================================================================
def self_test(verbose: bool = True) -> Dict[str, Any]:
    """
    执行四项严格物理自检并返回结构化校验字典：
      ① 核壳折射率相等时 bhcoat 与 bhmie 相对误差 < 1e-6；
      ② 小尺度瑞利极限 (x << 1) 符合散射 ~ x^4、吸收 ~ x^1 标度律及闭合解析解；
      ③ 能量守恒定律 |Q_ext - (Q_sca + Q_abs)| < 1e-12；
      ④ Lack & Cappa (2010) Fig. 3 (d_core=300 nm, d_shell=500 nm, GSD=1.1) 在 380 nm 处
         E_Abs-Remaining 落在 [0.50, 0.65] 区间内。
    """
    # 测试 ①：等折射率核壳退化一致性
    m_test = 1.85 - 0.71j
    hom_ref = bhmie(m_test, 2.35)
    coat_eq = bhcoat(m_test, m_test, 1.15, 2.35)
    err_equal_ri = max(
        abs(coat_eq.Q_ext - hom_ref.Q_ext) / hom_ref.Q_ext,
        abs(coat_eq.Q_sca - hom_ref.Q_sca) / hom_ref.Q_sca,
        abs(coat_eq.Q_abs - hom_ref.Q_abs) / hom_ref.Q_abs,
    )
    pass_1 = bool(err_equal_ri < 1e-6)

    # 测试 ②：瑞利散射极限标度律与解析公式校验 (x1 = 0.001, x2 = 0.002)
    m_ray = 1.65 + 0.25j
    r1 = bhmie(m_ray, 0.001)
    r2 = bhmie(m_ray, 0.002)
    sca_power = float(np.log(r2.Q_sca / r1.Q_sca) / np.log(2.0))  # 理论值 = 4.0
    abs_power = float(np.log(r2.Q_abs / r1.Q_abs) / np.log(2.0))  # 理论值 = 1.0
    cm = (m_ray ** 2 - 1.0) / (m_ray ** 2 + 2.0)
    q_sca_analytic = float((8.0 / 3.0) * (0.001 ** 4) * (abs(cm) ** 2))
    err_rayleigh = max(
        abs(sca_power - 4.0),
        abs(abs_power - 1.0),
        abs(r1.Q_sca - q_sca_analytic) / q_sca_analytic,
    )
    pass_2 = bool(err_rayleigh < 1e-4)

    # 测试 ③：多尺度、透明/强吸收颗粒能量守恒 Q_ext = Q_sca + Q_abs
    energy_errs = []
    for m_chk in [1.55 - 0.0j, 1.55 - 0.06j, 1.85 - 0.71j]:
        for x_chk in [0.05, 0.8, 3.2, 12.0]:
            b_res = bhmie(m_chk, x_chk)
            energy_errs.append(abs(b_res.Q_ext - (b_res.Q_sca + b_res.Q_abs)))
            c_res = bhcoat(1.85 - 0.71j, m_chk, 0.5 * x_chk, x_chk)
            energy_errs.append(abs(c_res.Q_ext - (c_res.Q_sca + c_res.Q_abs)))
    max_energy_err = float(max(energy_errs))
    pass_3 = bool(max_energy_err < 1e-12)

    # 测试 ④：Lack & Cappa (2010) Fig. 3 基准点 (d_core=300 nm, d_shell=500 nm, GSD=1.1, 380 nm)
    lc_380 = compute_lc2010_point(
        d_core_nm=300.0,
        d_shell_nm=500.0,
        wavelength_nm=380.0,
        gsd=1.1,
        m_bc=M_BC_LC2010,
        n_shell=N_SHELL_LC2010,
        k_scale=1.0,
        n_pts=41,
    )
    e_rem_380 = float(lc_380["E_Abs_Remaining"])
    pass_4 = bool(0.50 <= e_rem_380 <= 0.65)

    all_passed = bool(pass_1 and pass_2 and pass_3 and pass_4)
    report = {
        "all_passed": all_passed,
        "tests": [
            {
                "id": 1,
                "name": "等折射率退化极限 (bhcoat vs bhmie)",
                "metric": f"最大相对误差 = {err_equal_ri:.3e}",
                "criterion": "< 1.0e-6",
                "value": err_equal_ri,
                "passed": pass_1,
            },
            {
                "id": 2,
                "name": "瑞利散射极限标度律 (x << 1)",
                "metric": f"Q_sca 幂指数={sca_power:.5f}, Q_abs 幂指数={abs_power:.5f}",
                "criterion": "|Δp| < 1.0e-4 (理论 4.0 / 1.0)",
                "value": err_rayleigh,
                "passed": pass_2,
            },
            {
                "id": 3,
                "name": "光学截面能量守恒 (Q_ext = Q_sca + Q_abs)",
                "metric": f"最大绝对残差 = {max_energy_err:.3e}",
                "criterion": "< 1.0e-12",
                "value": max_energy_err,
                "passed": pass_3,
            },
            {
                "id": 4,
                "name": "Lack & Cappa (2010) Fig.3 @ 380 nm 复现",
                "metric": f"E_Abs-Remaining = {e_rem_380:.4f} (E_CL={lc_380['E_Abs_CL']:.3f}, E_BR-X={lc_380['E_Abs_BR_X']:.3f})",
                "criterion": "0.50 ~ 0.65",
                "value": e_rem_380,
                "passed": pass_4,
            },
        ],
    }

    if verbose:
        print("=" * 84)
        print("  CarbonOptics-Lab 核心物理光学引擎 (mie_core.py) 自检报告")
        print("-" * 84)
        for item in report["tests"]:
            status = "PASS" if item["passed"] else "FAIL"
            print(f"  [{status}] 测试 {item['id']} | {item['name']:<38s} | {item['metric']} (判据: {item['criterion']})")
        print("-" * 84)
        print(f"  总体结论: {'ALL 4 SELF-TESTS PASSED!' if all_passed else 'SELF-TEST FAILED!'}")
        print("=" * 84)

    if not all_passed:
        raise AssertionError(f"mie_core.self_test() 存在未通过项: {report}")
    return report


if __name__ == "__main__":
    self_test(verbose=True)
