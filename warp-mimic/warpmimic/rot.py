"""Rotation helpers as Warp functions (quaternions wxyz, matrices act on column vectors): the formulas of XMimic's
xmimic/rot.py and fast_nets.py (the elementwise mat_to_quat with its first-max tie rule)."""

import warp as wp


@wp.func
def quat_to_mat(qw: float, qx: float, qy: float, qz: float):
    n = wp.max(wp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0e-12)
    w = qw / n
    x = qx / n
    y = qy / n
    z = qz / n
    return wp.mat33(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
                    2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
                    2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))  # fmt: skip


@wp.func
def mat_to_quat(m: wp.mat33):
    """Largest-diagonal branch (first max on ties), normalized, w >= 0."""
    m00 = m[0, 0]
    m01 = m[0, 1]
    m02 = m[0, 2]
    m10 = m[1, 0]
    m11 = m[1, 1]
    m12 = m[1, 2]
    m20 = m[2, 0]
    m21 = m[2, 1]
    m22 = m[2, 2]
    qw = wp.sqrt(wp.max(1.0 + m00 + m11 + m22, 1.0e-10)) / 2.0
    qx = wp.sqrt(wp.max(1.0 + m00 - m11 - m22, 1.0e-10)) / 2.0
    qy = wp.sqrt(wp.max(1.0 - m00 + m11 - m22, 1.0e-10)) / 2.0
    qz = wp.sqrt(wp.max(1.0 - m00 - m11 + m22, 1.0e-10)) / 2.0
    q = wp.vec4(0.0)
    if qw >= qx and qw >= qy and qw >= qz:
        q = wp.vec4(qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw))
    elif qx >= qy and qx >= qz:
        q = wp.vec4((m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx))
    elif qy >= qz:
        q = wp.vec4((m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy))
    else:
        q = wp.vec4((m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz)
    n = wp.max(wp.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1.0e-12)
    q = q / n
    if q[0] < 0.0:
        q = -q
    return q


@wp.func
def quat_to_rotvec(q: wp.vec4):
    if q[0] < 0.0:
        q = -q
    v = wp.vec3(q[1], q[2], q[3])
    sin_half = wp.sqrt(wp.dot(v, v))
    half = wp.atan2(sin_half, q[0])
    scale = float(0.0)
    if sin_half < 1.0e-6:
        scale = 2.0 / wp.max(q[0], 1.0e-6)
    else:
        scale = 2.0 * half / (sin_half + 1.0e-12)
    return v * scale


@wp.func
def so3_log(R: wp.mat33):
    return quat_to_rotvec(mat_to_quat(R))


@wp.func
def skew(v: wp.vec3):
    return wp.mat33(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)


@wp.func
def so3_exp(v: wp.vec3):
    theta2 = wp.dot(v, v)
    theta = wp.sqrt(theta2 + 1.0e-12)
    a = float(0.0)
    b = float(0.0)
    if theta2 < 1.0e-8:
        a = 1.0 - theta2 / 6.0
        b = 0.5 - theta2 / 24.0
    else:
        a = wp.sin(theta) / theta
        b = (1.0 - wp.cos(theta)) / (theta2 + 1.0e-12)
    K = skew(v)
    return wp.identity(n=3, dtype=float) + a * K + b * (K @ K)


@wp.func
def rot_angle_sq(Ra: wp.mat33, Rb: wp.mat33):
    tr = float(0.0)
    for i in range(3):
        for j in range(3):
            tr += Ra[i, j] * Rb[i, j]
    c = wp.clamp((tr - 1.0) / 2.0, -1.0 + 1.0e-6, 1.0 - 1.0e-6)
    ang = wp.acos(c)
    return ang * ang


@wp.func
def yaw_mat(R: wp.mat33):
    fx = R[0, 0]
    fy = R[1, 0]
    n = wp.sqrt(fx * fx + fy * fy + 1.0e-9)
    c = fx / n
    s = fy / n
    return wp.mat33(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)


@wp.func
def sigmoid(x: float):
    """Numerically stable logistic function (its adjoint stays finite for large |x|)."""
    if x >= 0.0:
        return 1.0 / (1.0 + wp.exp(-x))
    e = wp.exp(x)
    return e / (1.0 + e)
