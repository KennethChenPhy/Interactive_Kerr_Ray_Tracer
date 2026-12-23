// Kerr null-geodesic tracer, Hamiltonian form (Vincent et al. 2011, §2.1).
// Double precision RK4. One thread per ray.

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

static const int ST_SOURCE = 0;
static const int ST_MISS = 1;
static const int ST_CAPTURED = 2;
static const int ST_TIMEOUT = 3;

struct GInv {
    double gtt, gtp, grr, gth, gpp;
};

struct GInvDer {
    GInv g;
    GInv dr;
    GInv dth;
};

__device__ static double clampd(double x, double lo, double hi) {
    return fmin(hi, fmax(lo, x));
}

__device__ static void bl_from_cart(double x, double y, double z,
                                    double &r, double &th, double &ph) {
    r = sqrt(x * x + y * y + z * z);
    if (r < 1e-15) {
        th = 0.0;
        ph = 0.0;
        return;
    }
    th = acos(clampd(z / r, -1.0, 1.0));
    ph = atan2(y, x);
}

__device__ static void cart_from_bl(double r, double th, double ph,
                                    double &x, double &y, double &z) {
    double s = sin(th);
    x = r * s * cos(ph);
    y = r * s * sin(ph);
    z = r * cos(th);
}

__device__ static void metric_and_deriv(double r, double th, double M, double a,
                                        GInvDer &out) {
    double s = sin(th);
    double c = cos(th);
    double s2 = s * s;
    if (s2 < 1e-24) s2 = 1e-24;
    double c2 = c * c;
    double rp = r * r + a * a;
    double Sigma = r * r + a * a * c2;
    double Delta = r * r - 2.0 * M * r + a * a;
    double A = rp * rp - a * a * Delta * s2;
    double SD = Sigma * Delta;
    double s2SD = SD * s2;

    out.g.gtt = -A / SD;
    out.g.gtp = -2.0 * M * a * r / SD;
    out.g.grr = Delta / Sigma;
    out.g.gth = 1.0 / Sigma;
    out.g.gpp = (Delta - a * a * s2) / s2SD;

    // r derivatives
    double dSigma_dr = 2.0 * r;
    double dDelta_dr = 2.0 * (r - M);
    double dA_dr = 4.0 * r * rp - a * a * s2 * dDelta_dr;
    double dSD_dr = dSigma_dr * Delta + Sigma * dDelta_dr;
    double SD2 = SD * SD;
    double Sigma2 = Sigma * Sigma;

    out.dr.gtt = -(dA_dr * SD - A * dSD_dr) / SD2;
    out.dr.gtp = -2.0 * M * a * (SD - r * dSD_dr) / SD2;
    out.dr.grr = (dDelta_dr * Sigma - Delta * dSigma_dr) / Sigma2;
    out.dr.gth = -dSigma_dr / Sigma2;
    {
        double num = Delta - a * a * s2;
        double den = s2SD;
        double dnum = dDelta_dr;
        double dden = dSD_dr * s2;
        out.dr.gpp = (dnum * den - num * dden) / (den * den);
    }

    // theta derivatives
    double dSigma_dth = -2.0 * a * a * c * s;
    double ds2_dth = 2.0 * s * c;
    double dA_dth = -a * a * Delta * ds2_dth;
    double dSD_dth = dSigma_dth * Delta;

    out.dth.gtt = -(dA_dth * SD - A * dSD_dth) / SD2;
    out.dth.gtp = 2.0 * M * a * r * dSD_dth / SD2;
    out.dth.grr = -Delta * dSigma_dth / Sigma2;
    out.dth.gth = -dSigma_dth / Sigma2;
    {
        double num = Delta - a * a * s2;
        double den = s2SD;
        double dnum = -a * a * ds2_dth;
        double dden = dSigma_dth * Delta * s2 + Sigma * Delta * ds2_dth;
        out.dth.gpp = (dnum * den - num * dden) / (den * den);
    }
}

__device__ static void rhs(const double y[8], double M, double a, double dy[8]) {
    double r = y[1];
    double th = y[2];
    double pt = y[4];
    double pr = y[5];
    double pth = y[6];
    double pph = y[7];
    GInvDer md;
    metric_and_deriv(r, th, M, a, md);
    dy[0] = md.g.gtt * pt + md.g.gtp * pph;
    dy[1] = md.g.grr * pr;
    dy[2] = md.g.gth * pth;
    dy[3] = md.g.gtp * pt + md.g.gpp * pph;
    dy[4] = 0.0;
    dy[5] = -0.5 * (md.dr.gtt * pt * pt + 2.0 * md.dr.gtp * pt * pph
                    + md.dr.grr * pr * pr + md.dr.gth * pth * pth
                    + md.dr.gpp * pph * pph);
    dy[6] = -0.5 * (md.dth.gtt * pt * pt + 2.0 * md.dth.gtp * pt * pph
                    + md.dth.grr * pr * pr + md.dth.gth * pth * pth
                    + md.dth.gpp * pph * pph);
    dy[7] = 0.0;
}

__device__ static void rk4_step(double y[8], double h, double M, double a) {
    double k1[8], k2[8], k3[8], k4[8], tmp[8];
    rhs(y, M, a, k1);
    for (int i = 0; i < 8; ++i) tmp[i] = y[i] + 0.5 * h * k1[i];
    rhs(tmp, M, a, k2);
    for (int i = 0; i < 8; ++i) tmp[i] = y[i] + 0.5 * h * k2[i];
    rhs(tmp, M, a, k3);
    for (int i = 0; i < 8; ++i) tmp[i] = y[i] + h * k3[i];
    rhs(tmp, M, a, k4);
    for (int i = 0; i < 8; ++i)
        y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
}

__device__ static void wrap_theta(double y[8]) {
    const double PI = 3.14159265358979323846;
    if (y[2] < 0.0) {
        y[2] = -y[2];
        y[3] += PI;
        y[6] = -y[6];
    } else if (y[2] > PI) {
        y[2] = 2.0 * PI - y[2];
        y[3] += PI;
        y[6] = -y[6];
    }
}

__device__ static int init_state(double x, double y, double z,
                                 double vx, double vy, double vz,
                                 double M, double a, double state[8]) {
    double r, th, ph;
    bl_from_cart(x, y, z, r, th, ph);
    double st = sin(th), ct = cos(th);
    double sp = sin(ph), cp = cos(ph);
    double rdot = st * cp * vx + st * sp * vy + ct * vz;
    double rsafe = fmax(r, 1e-14);
    double thdot = (ct * cp * vx + ct * sp * vy - st * vz) / rsafe;
    double phdot = 0.0;
    if (fabs(st) >= 1e-12) phdot = (-sp * vx + cp * vy) / (rsafe * st);

    double s2 = st * st;
    double c2 = ct * ct;
    double Sigma = r * r + a * a * c2;
    double Delta = r * r - 2.0 * M * r + a * a;
    if (Delta <= 0.0 || r <= 0.0) return 0;
    double gtt = -(1.0 - 2.0 * M * r / Sigma);
    double gtp = -2.0 * M * a * r * s2 / Sigma;
    double grr = Sigma / Delta;
    double gth = Sigma;
    double gpp = (r * r + a * a + 2.0 * M * a * a * r * s2 / Sigma) * s2;

    double A = gtt;
    double B = 2.0 * gtp * phdot;
    double C = grr * rdot * rdot + gth * thdot * thdot + gpp * phdot * phdot;
    double disc = B * B - 4.0 * A * C;
    if (disc < 0.0) disc = 0.0;
    double sd = sqrt(disc);
    double ut1 = (-B + sd) / (2.0 * A);
    double ut2 = (-B - sd) / (2.0 * A);
    double ut = fmax(ut1, ut2);

    state[0] = 0.0;
    state[1] = r;
    state[2] = th;
    state[3] = ph;
    state[4] = gtt * ut + gtp * phdot;
    state[5] = grr * rdot;
    state[6] = gth * thdot;
    state[7] = gtp * ut + gpp * phdot;
    return 1;
}

__device__ static double torus_centerline_distance(
    double px, double py, double pz,
    double hx, double hy, double hz,
    double major
) {
    double rx = px - hx;
    double ry = py - hy;
    double rz = pz - hz;
    double rho = sqrt(rx * rx + ry * ry);
    double dr = rho - major;
    return sqrt(dr * dr + rz * rz);
}

__device__ static void snap_to_torus(
    double &x, double &y, double &z,
    double hx, double hy, double hz,
    double major, double minor
) {
    double rx = x - hx;
    double ry = y - hy;
    double rho = sqrt(rx * rx + ry * ry);
    double cx, cy, cz;
    if (rho < 1e-15) {
        cx = hx + major;
        cy = hy;
        cz = hz;
    } else {
        cx = hx + major * rx / rho;
        cy = hy + major * ry / rho;
        cz = hz;
    }
    double dx = x - cx, dy = y - cy, dz = z - cz;
    double n = sqrt(dx * dx + dy * dy + dz * dz);
    if (n < 1e-15) {
        double ox = cx - hx, oy = cy - hy;
        double on = sqrt(ox * ox + oy * oy);
        if (on < 1e-15) {
            x = cx + minor;
            y = cy;
            z = cz;
            return;
        }
        x = cx + minor * ox / on;
        y = cy + minor * oy / on;
        z = cz;
        return;
    }
    double s = minor / n;
    x = cx + dx * s;
    y = cy + dy * s;
    z = cz + dz * s;
}

__device__ static int segment_torus_hit(
    double ax, double ay, double az, double ta,
    double bx, double by, double bz, double tb,
    double hx, double hy, double hz,
    double major, double minor,
    double &hitx, double &hity, double &hitz,
    double &hit_time
) {
    const int samples = 16;
    double prev_u = 0.0;
    int previous_inside = 0;
    for (int k = 0; k <= samples; ++k) {
        double u = (double)k / (double)samples;
        double px = ax + u * (bx - ax);
        double py = ay + u * (by - ay);
        double pz = az + u * (bz - az);
        double dist = torus_centerline_distance(px, py, pz, hx, hy, hz, major);
        int inside = dist <= minor;
        if (inside && (k == 0 || !previous_inside)) {
            double lo = prev_u;
            double hi = u;
            if (k > 0) {
                for (int b = 0; b < 20; ++b) {
                    double mid = 0.5 * (lo + hi);
                    double mx = ax + mid * (bx - ax);
                    double my = ay + mid * (by - ay);
                    double mz = az + mid * (bz - az);
                    if (torus_centerline_distance(mx, my, mz, hx, hy, hz, major) <= minor) hi = mid;
                    else lo = mid;
                }
            }
            hitx = ax + hi * (bx - ax);
            hity = ay + hi * (by - ay);
            hitz = az + hi * (bz - az);
            hit_time = ta + hi * (tb - ta);
            snap_to_torus(hitx, hity, hitz, hx, hy, hz, major, minor);
            return 1;
        }
        previous_inside = inside;
        prev_u = u;
    }
    return 0;
}

__device__ static double ray_step(
    double r, double rplus,
    double px, double py, double pz,
    int orbit,
    double orbit_radius,
    double hx, double hy, double hz,
    double radius
) {
    // Affine step is about one coordinate-time unit when the photon energy is near 1.
    // The long flight stays coarse; the step shrinks near the hole and the torus.
    double h = 0.08;
    double gap = fmax(r - rplus, 0.0);
    double h_bh = 0.08 * gap + 0.0004;
    if (h_bh < h) h = h_bh;
    if (orbit == 3) {
        double dist = torus_centerline_distance(px, py, pz, hx, hy, hz, orbit_radius);
        double gap = fabs(dist - radius);
        double h_torus = fmax(0.04 * gap, 0.02 * radius);
        if (h_torus < h) h = h_torus;
    }
    if (h < 2.0e-4) h = 2.0e-4;
    return h;
}

__device__ static int segment_disk_hit(
    double ax, double ay, double az,
    double bx, double by, double bz,
    double hx, double hy, double hz,
    double rin, double rout,
    double &hitx, double &hity, double &hitz
) {
    double z0 = az - hz;
    double z1 = bz - hz;
    if (z0 * z1 > 0.0) return 0;
    double dz = z0 - z1;
    double t = 0.0;
    if (fabs(dz) > 1e-15) t = z0 / dz;
    else if (fabs(z0) > 1e-9) return 0;
    t = clampd(t, 0.0, 1.0);
    hitx = ax + t * (bx - ax);
    hity = ay + t * (by - ay);
    hitz = hz;
    double rho = sqrt((hitx - hx) * (hitx - hx) + (hity - hy) * (hity - hy));
    if (!(rout > rin)) return (rho >= rin) ? 1 : 0;
    return (rho >= rin && rho <= rout) ? 1 : 0;
}

__device__ static double disk_opacity_at(
    double rho,
    double rin,
    double rmin,
    double rmax,
    int n_opacity,
    const double *opacity
) {
    if (rho < rin || n_opacity < 2 || opacity == nullptr || !(rmax > rmin) || !(rmin > 0.0)) return 0.0;
    if (rho > rmax) return 0.0;
    if (rho <= rmin) return opacity[0];
    if (rho >= rmax) return opacity[n_opacity - 1];
    double u = log(rho / rmin) / log(rmax / rmin) * (double)(n_opacity - 1);
    int i = (int)floor(u);
    if (i < 0) i = 0;
    if (i > n_opacity - 2) i = n_opacity - 2;
    double f = u - (double)i;
    return opacity[i] * (1.0 - f) + opacity[i + 1] * f;
}

__global__ void kerr_trace_kernel(
    int n,
    const double *origins,
    const double *dirs,
    double mass,
    double spin,
    double hx, double hy, double hz,
    double radius,
    double max_time,
    int orbit,
    double orbit_radius,
    double transmittance,
    int max_hits,
    double disk_rmin,
    double disk_rmax,
    int n_opacity,
    const double *opacity,
    int *status,
    double *hits,
    double *hit_times,
    int *hit_counts,
    double *multi_hits
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (max_hits < 1) max_hits = 1;
    hit_counts[i] = 0;

    double ox = origins[3 * i + 0];
    double oy = origins[3 * i + 1];
    double oz = origins[3 * i + 2];
    double dx = dirs[3 * i + 0];
    double dy = dirs[3 * i + 1];
    double dz = dirs[3 * i + 2];
    double dn = sqrt(dx * dx + dy * dy + dz * dz);
    if (dn < 1e-15) {
        status[i] = ST_TIMEOUT;
        hits[3 * i + 0] = ox;
        hits[3 * i + 1] = oy;
        hits[3 * i + 2] = oz;
        hit_times[i] = 0.0;
        return;
    }
    dx /= dn; dy /= dn; dz /= dn;

    hits[3 * i + 0] = ox;
    hits[3 * i + 1] = oy;
    hits[3 * i + 2] = oz;
    hit_times[i] = 0.0;

    // Straight Minkowski rays when there is no hole.
    if (mass <= 1e-8) {
        double px, py, pz;
        if (orbit == 2) {
            double ex = ox + dx * max_time;
            double ey = oy + dy * max_time;
            double ez = oz + dz * max_time;
            if (segment_disk_hit(ox, oy, oz, ex, ey, ez, hx, hy, hz, radius, disk_rmax, px, py, pz)) {
                hits[3 * i + 0] = px;
                hits[3 * i + 1] = py;
                hits[3 * i + 2] = pz;
                multi_hits[(i * max_hits) * 3 + 0] = px;
                multi_hits[(i * max_hits) * 3 + 1] = py;
                multi_hits[(i * max_hits) * 3 + 2] = pz;
                hit_counts[i] = 1;
                status[i] = ST_SOURCE;
            } else {
                hits[3 * i + 0] = ex;
                hits[3 * i + 1] = ey;
                hits[3 * i + 2] = ez;
                status[i] = ST_MISS;
            }
            return;
        }
        if (orbit == 3) {
            double ex = ox + dx * max_time;
            double ey = oy + dy * max_time;
            double ez = oz + dz * max_time;
            double emit_time = 0.0;
            if (segment_torus_hit(ox, oy, oz, 0.0, ex, ey, ez, -max_time, hx, hy, hz, orbit_radius, radius, px, py, pz, emit_time)) {
                hits[3 * i + 0] = px;
                hits[3 * i + 1] = py;
                hits[3 * i + 2] = pz;
                hit_times[i] = emit_time;
                status[i] = ST_SOURCE;
            } else {
                hits[3 * i + 0] = ex;
                hits[3 * i + 1] = ey;
                hits[3 * i + 2] = ez;
                status[i] = ST_MISS;
            }
            return;
        }
        hits[3 * i + 0] = ox + dx * max_time;
        hits[3 * i + 1] = oy + dy * max_time;
        hits[3 * i + 2] = oz + dz * max_time;
        status[i] = ST_MISS;
        return;
    }

    double M = mass;
    double a = spin;
    double rplus = M + sqrt(fmax(M * M - a * a, 0.0));
    double rstop = rplus + 0.02 * M;

    double lx = ox - hx, ly = oy - hy, lz = oz - hz;
    double r0 = sqrt(lx * lx + ly * ly + lz * lz);
    if (r0 <= rstop) {
        status[i] = ST_CAPTURED;
        return;
    }

    // dirs are telescope look directions. The incoming photon travels the other way,
    // and Gyoto follows that photon backward from the observer.
    double state[8];
    if (!init_state(lx, ly, lz, -dx, -dy, -dz, M, a, state)) {
        status[i] = ST_CAPTURED;
        return;
    }

    double prevx = ox, prevy = oy, prevz = oz;
    double prev_time = 0.0;
    double prev_r = r0;
    double escape_r = r0 + 8.0;
    if (orbit == 2) escape_r = fmax(escape_r, orbit_radius + 8.0);
    const int max_steps = 400000;
    int captured = 0;
    int done = 0;
    int result = ST_MISS;
    int hit_count = 0;
    int disk_armed = 1;
    double remain = 1.0;

    for (int step = 0; step < max_steps; ++step) {
        double r = state[1];
        double h = ray_step(
            r, rplus, prevx, prevy, prevz,
            orbit, orbit_radius,
            hx, hy, hz, radius
        );
        if (-state[0] + h > max_time) h = fmax(1e-6, max_time + state[0]);
        rk4_step(state, -h, M, a);
        wrap_theta(state);

        if (!isfinite(state[1]) || !isfinite(state[2]) || state[1] <= 0.0) {
            result = ST_CAPTURED;
            captured = 1;
            done = 1;
            break;
        }

        double cx, cy, cz;
        cart_from_bl(state[1], state[2], state[3], cx, cy, cz);
        double wx = cx + hx, wy = cy + hy, wz = cz + hz;
        double rr = sqrt(cx * cx + cy * cy + cz * cz);

        if (rr <= rstop) {
            if (hit_count == 0) {
                hits[3 * i + 0] = wx;
                hits[3 * i + 1] = wy;
                hits[3 * i + 2] = wz;
            }
            result = ST_CAPTURED;
            captured = 1;
            done = 1;
            break;
        }

        if (rr > escape_r && rr > prev_r) {
            if (hit_count == 0) {
                hits[3 * i + 0] = wx;
                hits[3 * i + 1] = wy;
                hits[3 * i + 2] = wz;
            }
            result = ST_MISS;
            done = 1;
            break;
        }

        double hxhit, hyhit, hzhit;
        int hit = 0;
        double emit_time = 0.0;
        if (orbit == 2 && disk_armed) {
            hit = segment_disk_hit(
                prevx, prevy, prevz, wx, wy, wz,
                hx, hy, hz, radius, disk_rmax,
                hxhit, hyhit, hzhit
            );
        } else if (orbit == 3) {
            hit = segment_torus_hit(
                prevx, prevy, prevz, prev_time,
                wx, wy, wz, state[0],
                hx, hy, hz, orbit_radius, radius,
                hxhit, hyhit, hzhit, emit_time
            );
        }
        if (hit) {
            if (hit_count == 0) {
                hits[3 * i + 0] = hxhit;
                hits[3 * i + 1] = hyhit;
                hits[3 * i + 2] = hzhit;
                hit_times[i] = emit_time;
            }
            if (hit_count < max_hits) {
                int slot = (i * max_hits + hit_count) * 3;
                multi_hits[slot + 0] = hxhit;
                multi_hits[slot + 1] = hyhit;
                multi_hits[slot + 2] = hzhit;
                hit_count += 1;
                hit_counts[i] = hit_count;
            }
            result = ST_SOURCE;
            if (orbit != 2) {
                done = 1;
                break;
            }
            disk_armed = 0;
            double rho = sqrt((hxhit - hx) * (hxhit - hx) + (hyhit - hy) * (hyhit - hy));
            double opacity_hit = disk_opacity_at(rho, radius, disk_rmin, disk_rmax, n_opacity, opacity);
            double real_t = transmittance * (1.0 - opacity_hit);
            if (real_t < 0.0) real_t = 0.0;
            remain *= real_t;
            if (real_t <= 0.0 || remain < 0.1 || hit_count >= max_hits) {
                done = 1;
                break;
            }
        }
        if (orbit == 2 && !disk_armed && fabs(wz - hz) > 1.0e-3) disk_armed = 1;

        if (state[0] <= -max_time + 1e-12) {
            if (hit_count == 0) {
                hits[3 * i + 0] = wx;
                hits[3 * i + 1] = wy;
                hits[3 * i + 2] = wz;
            }
            result = ST_MISS;
            done = 1;
            break;
        }

        prevx = wx; prevy = wy; prevz = wz;
        prev_time = state[0];
        prev_r = rr;
    }

    if (!done) {
        double cx, cy, cz;
        cart_from_bl(state[1], state[2], state[3], cx, cy, cz);
        if (hit_count == 0) {
            hits[3 * i + 0] = cx + hx;
            hits[3 * i + 1] = cy + hy;
            hits[3 * i + 2] = cz + hz;
        }
        result = hit_count > 0 ? ST_SOURCE : (captured ? ST_CAPTURED : ST_MISS);
    }
    if (hit_count > 0) result = ST_SOURCE;
    status[i] = result;
}

extern "C" int kerr_cuda_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) return 0;
    return 1;
}

extern "C" int kerr_cuda_info(
    int *major,
    int *minor,
    int *sms,
    int *max_threads_per_block,
    int *warp,
    unsigned long long *free_bytes,
    unsigned long long *total_bytes
) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return 1;
    size_t free_mem = 0;
    size_t total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) return 1;
    if (major) *major = prop.major;
    if (minor) *minor = prop.minor;
    if (sms) *sms = prop.multiProcessorCount;
    if (max_threads_per_block) *max_threads_per_block = prop.maxThreadsPerBlock;
    if (warp) *warp = prop.warpSize;
    if (free_bytes) *free_bytes = (unsigned long long)free_mem;
    if (total_bytes) *total_bytes = (unsigned long long)total_mem;
    return 0;
}

extern "C" int kerr_trace_batch(
    int n,
    const double *h_origins,
    const double *h_dirs,
    double mass,
    double spin,
    const double *h_hole,
    double radius,
    double max_time,
    int orbit,
    double orbit_radius,
    double transmittance,
    int max_hits,
    double disk_rmin,
    double disk_rmax,
    int n_opacity,
    const double *h_opacity,
    int *h_status,
    double *h_hits,
    double *h_times,
    int *h_hit_counts,
    double *h_multi_hits
) {
    if (n <= 0) return 0;
    if (max_hits < 1) max_hits = 1;
    double *d_origins = nullptr, *d_dirs = nullptr, *d_hits = nullptr, *d_times = nullptr, *d_multi = nullptr;
    double *d_opacity = nullptr;
    int *d_status = nullptr, *d_counts = nullptr;
    size_t vbytes = sizeof(double) * (size_t)n * 3;
    size_t tbytes = sizeof(double) * (size_t)n;
    size_t sbytes = sizeof(int) * (size_t)n;
    size_t mbytes = sizeof(double) * (size_t)n * (size_t)max_hits * 3;
    size_t obytes = sizeof(double) * (size_t)(n_opacity > 0 ? n_opacity : 0);

    if (cudaMalloc(&d_origins, vbytes) != cudaSuccess) return 1;
    if (cudaMalloc(&d_dirs, vbytes) != cudaSuccess) { cudaFree(d_origins); return 1; }
    if (cudaMalloc(&d_hits, vbytes) != cudaSuccess) {
        cudaFree(d_origins); cudaFree(d_dirs); return 1;
    }
    if (cudaMalloc(&d_times, tbytes) != cudaSuccess) {
        cudaFree(d_origins); cudaFree(d_dirs); cudaFree(d_hits); return 1;
    }
    if (cudaMalloc(&d_status, sbytes) != cudaSuccess) {
        cudaFree(d_origins); cudaFree(d_dirs); cudaFree(d_hits); cudaFree(d_times); return 1;
    }
    if (cudaMalloc(&d_counts, sbytes) != cudaSuccess) {
        cudaFree(d_origins); cudaFree(d_dirs); cudaFree(d_hits); cudaFree(d_times); cudaFree(d_status); return 1;
    }
    if (cudaMalloc(&d_multi, mbytes) != cudaSuccess) {
        cudaFree(d_origins); cudaFree(d_dirs); cudaFree(d_hits); cudaFree(d_times); cudaFree(d_status); cudaFree(d_counts); return 1;
    }
    if (obytes > 0) {
        if (h_opacity == nullptr || cudaMalloc(&d_opacity, obytes) != cudaSuccess) {
            cudaFree(d_origins); cudaFree(d_dirs); cudaFree(d_hits); cudaFree(d_times);
            cudaFree(d_status); cudaFree(d_counts); cudaFree(d_multi); return 1;
        }
        cudaMemcpy(d_opacity, h_opacity, obytes, cudaMemcpyHostToDevice);
    }

    cudaMemcpy(d_origins, h_origins, vbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dirs, h_dirs, vbytes, cudaMemcpyHostToDevice);

    int device = 0;
    cudaDeviceProp prop;
    int threads = 128;
    if (cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        int warp = prop.warpSize > 0 ? prop.warpSize : 32;
        threads = warp * 4;
        if (threads > prop.maxThreadsPerBlock) threads = prop.maxThreadsPerBlock;
        if (threads < warp) threads = warp;
    }
    int blocks = (n + threads - 1) / threads;
    kerr_trace_kernel<<<blocks, threads>>>(
        n, d_origins, d_dirs, mass, spin,
        h_hole[0], h_hole[1], h_hole[2],
        radius, max_time,
        orbit, orbit_radius,
        transmittance, max_hits,
        disk_rmin, disk_rmax, n_opacity, d_opacity,
        d_status, d_hits, d_times, d_counts, d_multi
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_origins); cudaFree(d_dirs); cudaFree(d_hits); cudaFree(d_times);
        cudaFree(d_status); cudaFree(d_counts); cudaFree(d_multi); cudaFree(d_opacity);
        return 2;
    }
    cudaMemcpy(h_status, d_status, sbytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hits, d_hits, vbytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_times, d_times, tbytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hit_counts, d_counts, sbytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_multi_hits, d_multi, mbytes, cudaMemcpyDeviceToHost);

    cudaFree(d_origins); cudaFree(d_dirs); cudaFree(d_hits); cudaFree(d_times);
    cudaFree(d_status); cudaFree(d_counts); cudaFree(d_multi); cudaFree(d_opacity);
    return 0;
}
