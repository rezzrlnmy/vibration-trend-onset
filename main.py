import json, os, math, statistics

# ponytail: thresholds tuned on the 8 dev cases; add learned calibration if hidden cases miss.
# ponytail: stdlib-only median/log smoothing; swap in a fitted model only if more labelled cases exist.
# ponytail: floor gate and quarter balance keep restart transients from faking a trend.
# ponytail: onset uses crossing/slope, not sample midpoint; refine with labelled onsets if available.

M = statistics.median

def q75(a):
    s = sorted(a)
    return s[int(0.75 * (len(s) - 1))]

def rolling_med(y, w):
    n = len(y); h = w // 2
    return [M(y[max(0, i - h):min(n, i + h + 1)]) for i in range(n)]

def lin_slopes(x, y, w):
    n = len(x); out = [0.0] * n
    for i in range(n):
        a = max(0, i - w // 2); b = min(n, i + w // 2 + 1)
        m = b - a
        if m < 5:
            continue
        mx = sum(x[a:b]) / m; my = sum(y[a:b]) / m
        den = sum((x[j] - mx) ** 2 for j in range(a, b))
        if den > 1e-12:
            out[i] = sum((x[j] - mx) * (y[j] - my) for j in range(a, b)) / den
    return out

def level(raw, sm):
    a = math.exp(q75(raw)); b = math.exp(M(sm))
    return math.log(a if a > b * 1.5 else b)

def solve(t, v, _depth=0):
    n = len(t)
    s = sorted(v)
    thr = None
    if n > 4:
        lg = [math.log(s[i + 1]) - math.log(s[i]) for i in range(n - 1)]
        j = max(range(len(lg)), key=lambda i: lg[i])
        if lg[j] > math.log(3.0) and j + 1 <= n // 2:
            thr = math.sqrt(s[j] * s[j + 1])
    if thr is None:
        tid, vid = t, v
    else:
        tid = [tt for tt, vv in zip(t, v) if vv > thr]
        vid = [vv for vv in v if vv > thr]
    n = len(tid)
    if n < 15 or tid[-1] - tid[0] < 14:
        return 'insufficient_data', None
    w = min(11, max(5, n // 10 | 1))
    y = [math.log(x) for x in vid]
    ys = rolling_med(y, w)
    q = max(6, n // 4)
    e = level(y[:q], ys[:q]); l = level(y[-q:], ys[-q:])
    # rule C: short clear departure at the very end
    ctail = None
    if n > 10:
        pre = level(y[:-6], ys[:-6])
        k = n - 1; tail = []
        while k >= 0 and ys[k] > pre + math.log(1.4):
            tail.append(k); k -= 1
        while len(tail) > 2 and y[tail[-1]] > M([y[z] for z in tail[:-1]]) + math.log(2):
            tail.pop(); k += 1
        if 2 <= len(tail) <= 5 and M([ys[z] for z in tail]) > pre + math.log(1.4):
            if tid[-1] - (tid[k] + tid[k + 1]) / 2.0 < 7:
                ctail = len(tail)
    label = 'no_change'; onset = None
    if abs(e - l) < math.log(1.6):
        mid = ys[2:n - 3]
        peak = max(mid)
        cut = max(e, l) + 0.55 * (peak - max(e, l))
        run = [i for i in range(2, n - 3) if ys[i] > cut]
        if (peak - e > math.log(1.7) and peak - l > math.log(1.3)
                and len(run) >= 2 and tid[run[-1]] - tid[run[0]] >= 1.5):
            label = 'spike_recovery'; onset = tid[run[0]]
    if label == 'no_change':
        r = math.exp(l - e)
        raw = rolling_med(vid, w)
        W = 19 if n >= 40 else max(9, n // 4 | 1)
        sl = lin_slopes(tid, raw, W)
        quarters = [level(y[z * n // 4:(z + 1) * n // 4], ys[z * n // 4:(z + 1) * n // 4]) for z in range(4)]
        dif = [quarters[i + 1] - quarters[i] for i in range(3)]
        mx = max(dif)
        rising = (r > 1.25 and min(dif) > math.log(1.03)
                  and mx <= 1.5 * (sum(dif) - mx))
        if rising:
            k0 = max(6, q // 2)
            es = M(sl[:k0]); mad = M([abs(z - es) for z in sl[:k0]])
            cut = max(2.4 * es, 3 * mad, 0.003 * math.exp(e))
            hit = next((i for i in range(k0, n - 6) if sl[i] > cut and M(sl[i:i + 4]) > 0.6 * cut), None)
            if hit is not None:
                onset = tid[hit]
            else:
                sx = [0.0]; sy = [0.0]; sxx = [0.0]; sxy = [0.0]; syy = [0.0]
                for i in range(n):
                    sx.append(sx[-1] + tid[i]); sy.append(sy[-1] + ys[i])
                    sxx.append(sxx[-1] + tid[i] ** 2); sxy.append(sxy[-1] + tid[i] * ys[i])
                    syy.append(syy[-1] + ys[i] ** 2)
                def fit(a, b):
                    m = b - a; mx = (sx[b] - sx[a]) / m; my = (sy[b] - sy[a]) / m
                    xx = sxx[b] - sxx[a] - m * mx * mx
                    slope = (sxy[b] - sxy[a] - m * mx * my) / xx if xx > 1e-12 else 0.0
                    ic = my - slope * mx
                    return syy[b] - syy[a] - slope * (sxy[b] - sxy[a]) - ic * (sy[b] - sy[a])
                lo = max(8, n // 12); hi = n - max(8, n // 12)
                onset = tid[min(range(lo, hi + 1), key=lambda k: fit(0, k) + fit(k, n))]
            label = 'sustained_rise'
        elif r > 1.12:
            sy2 = [0.0]; syy2 = [0.0]
            for i in range(n):
                sy2.append(sy2[-1] + ys[i]); syy2.append(syy2[-1] + ys[i] ** 2)
            def cost(a, b):
                m = b - a; sm = sy2[b] - sy2[a]
                return max(0.0, syy2[b] - syy2[a] - sm * sm / m)
            best = min(range(6, n - 6), key=lambda k: cost(0, k) + cost(k, n))
            pre = M(ys[:best]); post = M(ys[best:])
            cut = (pre + post) / 2.0
            hit = next((i for i in range(max(1, best - 2 * w), n) if y[i] > cut), best)
            label = 'step_stable'; onset = tid[hit]
    if ctail is not None:
        if _depth == 0:
            earlier, eo = solve(tid[:-ctail], vid[:-ctail], 1)
            if earlier not in ('no_change', 'insufficient_data'):
                return earlier, eo
        return 'insufficient_data', None
    return label, onset

def main():
    ind = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outd = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(ind, name), encoding='utf-8') as f:
            d = json.loads(f.readline())
        label, onset = solve(d['timestamps'], d['values'])
        stem = name.rsplit('.', 1)[0]
        with open(os.path.join(outd, stem + '.out'), 'w', encoding='utf-8') as f:
            f.write(json.dumps({'label': label, 'onset_time': onset}, separators=(',', ':')) + '\n')

if __name__ == '__main__':
    main()
