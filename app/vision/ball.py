"""공 궤적 추출.

YOLO의 sports ball 검출은 작고 자주 놓치며, 관중석 공·하얀 점을 잘못 잡기도 한다.
1) 직전 궤적에서 예측한 위치 근처 후보를 우선 선택(게이팅)
2) 앞뒤와 동떨어진 튀는 점 제거
3) 짧은 공백은 선형 보간 (긴 공백은 비워 둔다 — 이벤트 판정이 '모름'으로 처리)
4) 카메라가 공을 따라 돌아가는 동안의 공백은 화면 이동을 따라 잇는다
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

BallCand = Tuple[float, float, float]   # cx, cy (px), conf
BallPos = Optional[Tuple[float, float]]


Feet = Sequence[Tuple[float, float]]     # 그 장면 선수들의 발 위치 (후보와 같은 좌표)


def _near_feet(x: float, y: float, feet: Optional[Feet], r: float) -> bool:
    return bool(feet) and any((x - fx) ** 2 + (y - fy) ** 2 <= r * r for fx, fy in feet)


def select_ball_positions(cands_per_frame: Sequence[Sequence[BallCand]], times: Sequence[float],
                          frame_w: float, min_conf_new: float = 0.3,
                          max_speed_frac: float = 0.45, base_gate_frac: float = 0.03,
                          memory_s: float = 1.0, feet_per_frame: Optional[Sequence[Feet]] = None,
                          reacquire_s: float = 4.0, near_frac: float = 0.08,
                          still_s: float = 2.0, still_frac: float = 0.015, far_frac: float = 0.25,
                          long_gap_s: float = 0.5) -> List[BallPos]:
    """프레임별 후보 → 프레임별 공 위치(px) 또는 None.

    feet_per_frame(선수 발 위치)을 주면 경기장 주변의 다른 공으로 건너뛰지 않게 한다 (바모스전 2쿼터 실측:
    표시된 공이 순간이동한 41곳 중 확대해 본 6곳 대부분이 벤치 옆·경기장 밖·다른 선수 발밑의 여분 공이었다).
    - 공을 새로 찾을 때: 선수 곁의 후보가 있으면 그중에서, 놓친 지 reacquire_s 안이면 마지막 위치에 가까운 것을 고른다.
    - 공을 놓친 지 long_gap_s가 넘으면 추적 범위가 크게 넓어지는데, 그때 먼 곳의 후보는 선수 곁에 있을 때만 받는다.
    - 다시 찾을 때 마지막 위치에서 화면 폭의 far_frac보다 멀고 선수 곁도 아닌 후보는 받지 않는다.
    - 따라가던 공이 still_s 넘게 제자리에 있고 그동안 곁에 선수가 없는데, 선수 곁에 강한 후보가 있으면 그쪽으로 옮긴다
      (터치라인 밖에 놓인 여분 공에 붙잡혀 경기 공을 못 따라가던 경우)."""
    out: List[BallPos] = []
    last: Optional[Tuple[float, float, float]] = None  # (t, x, y)
    vel = (0.0, 0.0)
    near_r = near_frac * frame_w
    anchor: Optional[Tuple[float, float, float]] = None   # 제자리 판정 기준 (t, x, y)
    last_near_t = -1e9                                   # 따라가던 공 곁에 선수가 마지막으로 있던 시각
    long_gate = max_speed_frac * frame_w * long_gap_s + base_gate_frac * frame_w
    for f, (cands, t) in enumerate(zip(cands_per_frame, times)):
        feet = feet_per_frame[f] if feet_per_frame is not None else None
        chosen = None
        abandoned = None
        tracking = last is not None and t - last[0] <= memory_s
        if (tracking and feet_per_frame is not None and anchor is not None
                and t - anchor[0] >= still_s and t - last_near_t >= still_s):
            # 혼자 멈춰 있는 공 — 선수 곁에 강한 후보가 있으면 놓아 주고 다시 찾는다
            if any(c[2] >= min_conf_new and _near_feet(c[0], c[1], feet, near_r) for c in cands):
                tracking = False
                anchor = None
                abandoned = (last[1], last[2])
        if tracking:
            dt = t - last[0]
            px, py = last[1] + vel[0] * dt, last[2] + vel[1] * dt
            gate = max_speed_frac * frame_w * dt + base_gate_frac * frame_w
            best = None
            for cx, cy, conf in cands:
                d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                if d > gate or (feet_per_frame is not None and dt > long_gap_s and d > long_gate
                                and not _near_feet(cx, cy, feet, near_r)):
                    continue
                if best is None or d - 50 * conf < best[0]:
                    best = (d - 50 * conf, cx, cy)
            if best:
                chosen = (best[1], best[2])
        # 최근 궤적이 살아 있으면 멀리 떨어진 후보로 갈아타지 않는다(가림 중 오검출 방지).
        if chosen is None and not tracking:
            strong = [c for c in cands if c[2] >= min_conf_new]
            recent = feet_per_frame is not None and last is not None and t - last[0] <= reacquire_s
            if abandoned is not None:
                # 놓아 준 공은 다시 고르지 않고, 거리 기준도 그 공에서 재지 않는다
                strong = [c for c in strong if ((c[0] - abandoned[0]) ** 2 + (c[1] - abandoned[1]) ** 2) ** 0.5
                          > base_gate_frac * frame_w]
                recent = False
            elif recent:
                strong = [c for c in strong if _near_feet(c[0], c[1], feet, near_r)
                          or ((c[0] - last[1]) ** 2 + (c[1] - last[2]) ** 2) ** 0.5 <= far_frac * frame_w]
            if strong and feet_per_frame is not None:
                # 선수 곁의 후보가 있으면 그중에서만 고른다 — 벤치 옆에 놓인 여분 공은 경기 공보다 또렷하게 잡히기 쉽다
                near = [c for c in strong if _near_feet(c[0], c[1], feet, near_r)]
                strong = near or strong
            if strong:

                def score(c: BallCand) -> float:
                    sc = c[2]
                    if recent:
                        sc -= 0.4 * ((c[0] - last[1]) ** 2 + (c[1] - last[2]) ** 2) ** 0.5 / frame_w
                    return sc
                cx, cy, _ = max(strong, key=score)
                chosen = (cx, cy)
        if chosen is not None:
            if last is not None and t - last[0] <= memory_s and t > last[0]:
                dt = t - last[0]
                nv = ((chosen[0] - last[1]) / dt, (chosen[1] - last[2]) / dt)
                vel = (0.5 * vel[0] + 0.5 * nv[0], 0.5 * vel[1] + 0.5 * nv[1])
            else:
                vel = (0.0, 0.0)
            if anchor is None or ((chosen[0] - anchor[1]) ** 2 + (chosen[1] - anchor[2]) ** 2) ** 0.5 > still_frac * frame_w:
                anchor = (t, chosen[0], chosen[1])
            if feet_per_frame is None or _near_feet(chosen[0], chosen[1], feet, near_r):
                last_near_t = t
            last = (t, chosen[0], chosen[1])
        out.append(chosen)
    return drop_excursions(remove_spikes(out, times, frame_w), times, frame_w)


def merge_bidir(fwd: Sequence[BallPos], rev: Sequence[BallPos], times: Sequence[float], frame_w: float,
                speed_frac: float = 0.6, base_frac: float = 0.03) -> List[BallPos]:
    """앞으로 고른 궤적의 빈 곳만 뒤로 고른 점으로 채운다. 채운 점은 빈 곳 양 끝의 앞쪽 점에서 끊김 없이 이어져야 한다.

    예전에는 빈 장면마다 뒤쪽 점을 그냥 넣어서, 두 방향이 서로 다른 공을 따라간 구간에서는 공 표시가 한 장면씩
    두 공 사이를 번갈아 튀었다. 빈 곳 왼쪽 끝에서 이어지는 데까지, 오른쪽 끝에서 거슬러 이어지는 데까지만 받는다."""
    out = list(fwd)
    vmax, base = speed_frac * frame_w, base_frac * frame_w

    def ok(p, tp, q, tq) -> bool:
        return ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 <= vmax * abs(tq - tp) + base

    n, i = len(out), 0
    while i < n:
        if fwd[i] is not None:
            i += 1
            continue
        j = i
        while j < n and fwd[j] is None:
            j += 1
        if i == 0 and j == n:
            out[i:j] = rev[i:j]
            break
        if i > 0:
            pk = i - 1
            for k in range(i, j):
                if rev[k] is None:
                    continue
                if not ok(out[pk], times[pk], rev[k], times[k]):
                    break
                out[k], pk = rev[k], k
        if j < n:
            pk = j
            for k in range(j - 1, i - 1, -1):
                if rev[k] is None:
                    continue
                if not ok(fwd[pk] if pk == j else rev[pk], times[pk], rev[k], times[k]):
                    break
                out[k], pk = rev[k], k
        i = j
    return out


def select_ball_positions_bidir(cands_per_frame: Sequence[Sequence[BallCand]], times: Sequence[float],
                                frame_w: float, min_conf_new: float = 0.3, memory_s: float = 1.0,
                                feet_per_frame: Optional[Sequence[Feet]] = None) -> List[BallPos]:
    """앞으로 한 번, 뒤로 한 번 추적해서 합친다.

    앞으로만 추적하면 공을 놓친 뒤 강한 후보(min_conf_new)가 나올 때까지 약한 후보를 못 쓴다. 뒤로 추적하면
    다시 잡힌 공에서 거꾸로 거슬러 올라가며 그 사이의 약한 후보를 궤적 근처에서만 받는다.
    앞쪽 결과의 빈 곳만, 앞쪽 점과 이어지는 뒤쪽 점으로 채운다(merge_bidir). 합친 뒤 튀는 점·묶음은 다시 지운다."""
    fwd = select_ball_positions(cands_per_frame, times, frame_w, min_conf_new=min_conf_new, memory_s=memory_s,
                                feet_per_frame=feet_per_frame)
    rev_t = [-t for t in reversed(times)]
    rev = list(reversed(select_ball_positions(
        list(reversed(cands_per_frame)), rev_t, frame_w, min_conf_new=min_conf_new, memory_s=memory_s,
        feet_per_frame=list(reversed(feet_per_frame)) if feet_per_frame is not None else None)))
    merged = merge_bidir(fwd, rev, times, frame_w)
    out = drop_short_hops(drop_excursions(remove_spikes(merged, times, frame_w), times, frame_w), times, frame_w)
    return drop_lone_points(out, times, frame_w)


def drop_short_hops(pos: List[BallPos], times: Sequence[float], frame_w: float, max_len_s: float = 0.7,
                    min_frac: float = 0.08, speed_frac: float = 0.8, gap_s: float = 0.5,
                    passes: int = 3) -> List[BallPos]:
    """순간이동으로 붙은 두 갈래 중 짧은 쪽(max_len_s 이하)을 지운다.

    공은 하나인데 공처럼 보이는 흰 물체(물병·콘·장갑·흰 축구화)를 한두 장면 잡으면, 길게 이어지던 궤적이 그쪽으로
    순간이동했다가 다시 넘어간다. drop_excursions는 '갔다가 같은 자리로 돌아오는' 경우만 지워서, 돌아오지 않고
    다른 궤적으로 이어지는 경우가 남았다 (바모스전 2쿼터: 표시된 공의 순간이동 43번 → 이 규칙 뒤 14번, 직접 검출 0.7% 지움).
    순간이동 = 0.5초 안에 화면 폭의 min_frac보다 멀리, speed_frac배/초보다 빠르게 옮겨 감."""
    out = list(pos)
    for _ in range(passes):
        idx = [i for i, p in enumerate(out) if p is not None]
        if not idx:
            break
        segs: List[List[int]] = [[idx[0]]]
        hop_before: List[bool] = [False]
        for a, b in zip(idx, idx[1:]):
            dt = times[b] - times[a]
            d = ((out[a][0] - out[b][0]) ** 2 + (out[a][1] - out[b][1]) ** 2) ** 0.5
            hop = 0 < dt <= gap_s and d > min_frac * frame_w and d / dt > speed_frac * frame_w
            if not hop and dt <= gap_s and d <= 0.6 * frame_w * dt + 0.03 * frame_w:
                segs[-1].append(b)
            else:
                segs.append([b])
                hop_before.append(hop)
        dur = [times[sg[-1]] - times[sg[0]] for sg in segs]
        changed = False
        for i, sg in enumerate(segs):
            nb = []
            if hop_before[i]:
                nb.append(dur[i - 1])
            if i + 1 < len(segs) and hop_before[i + 1]:
                nb.append(dur[i + 1])
            if nb and dur[i] <= max_len_s and dur[i] < max(nb):
                for k in sg:
                    out[k] = None
                changed = True
        if not changed:
            break
    return out


def drop_lone_points(pos: List[BallPos], times: Sequence[float], frame_w: float, max_len_s: float = 0.1,
                     outer_s: float = 3.0, far_frac: float = 0.15, gap_s: float = 0.5, passes: int = 3) -> List[BallPos]:
    """공을 한동안 놓친 사이 한두 장면만 엉뚱한 곳(다른 선수 발밑)을 잡은 외딴 점을 지운다.

    앞뒤 직접 검출(outer_s 이내)은 서로 가까운데 이 점만 화면 폭 far_frac보다 멀리 떨어져 있으면 공이 아니다.
    공을 오래 놓친 뒤라 속도로는 걸러지지 않던 경우 (바모스전 2쿼터 0:22·6:09, 영상 확인)."""
    out = list(pos)
    for _ in range(passes):
        idx = [i for i, p in enumerate(out) if p is not None]
        if len(idx) < 3:
            break
        segs: List[List[int]] = [[idx[0]]]
        for a, b in zip(idx, idx[1:]):
            dt = times[b] - times[a]
            d = ((out[a][0] - out[b][0]) ** 2 + (out[a][1] - out[b][1]) ** 2) ** 0.5
            if dt <= gap_s and d <= 0.6 * frame_w * dt + 0.03 * frame_w:
                segs[-1].append(b)
            else:
                segs.append([b])
        dist = lambda i, j: ((out[i][0] - out[j][0]) ** 2 + (out[i][1] - out[j][1]) ** 2) ** 0.5
        drop: List[int] = []
        for n in range(1, len(segs) - 1):
            sg, a, z = segs[n], segs[n - 1][-1], segs[n + 1][0]
            if times[sg[-1]] - times[sg[0]] > max_len_s or times[z] - times[a] > outer_s:
                continue
            far = min(dist(a, sg[0]), dist(sg[-1], z))
            if far > far_frac * frame_w and dist(a, z) < 0.5 * far:
                drop.extend(sg)
        if not drop:
            break
        for k in drop:
            out[k] = None
    return out


def in_play_candidates(balls: Sequence[BallCand], persons: Sequence[Tuple[Tuple[float, float, float, float], float]],
                       frame_h: float, margin_h: float = 3.0, top_frac: float = 0.04) -> List[BallCand]:
    """경기가 벌어지는 곳 밖의 공 후보를 버린다 (원래 화면 좌표).

    야간 경기 실측(바모스전): 공 후보의 약 30%가 벤치 옆 터치라인 밖에 놓인 여분의 공, 약 25%가 화면 맨 위 조명이었다.
    선수 발 위치의 10~90% 범위를 선수 키의 margin_h배만큼 넓힌 상자를 경기 영역으로 보고, 그 밖의 후보와
    화면 맨 위(top_frac) 후보를 버린다. 벤치·코치 몇 명은 백분위로 걸러진다. 사람이 거의 없으면 그대로 둔다.
    """
    if len(persons) < 4:
        return [b for b in balls if b[1] >= top_frac * frame_h]
    xs = np.array([(b[0] + b[2]) / 2 for b, _ in persons])
    ys = np.array([b[3] for b, _ in persons])
    h = float(np.median([b[3] - b[1] for b, _ in persons]))
    x0, x1 = np.percentile(xs, 10) - margin_h * h, np.percentile(xs, 90) + margin_h * h
    y0, y1 = np.percentile(ys, 10) - margin_h * h, np.percentile(ys, 90) + margin_h * h
    return [b for b in balls if x0 <= b[0] <= x1 and y0 <= b[1] <= y1 and b[1] >= top_frac * frame_h]


def soften_out_of_play(balls: Sequence[BallCand], persons: Sequence[Tuple[Tuple[float, float, float, float], float]],
                       frame_h: float, cap_conf: float, top_frac: float = 0.04) -> List[BallCand]:
    """경기 영역 밖 후보를 버리는 대신 신뢰도를 cap_conf로 낮춘다(화면 맨 위 조명은 그대로 버린다).

    cap_conf를 새 궤적 시작 기준보다 낮게 주면, 영역 밖 후보는 이미 따라가던 공을 이어 갈 때만 쓰이고
    공을 새로 찾는 데는 못 쓰인다(벤치 옆 여분의 공으로 궤적이 시작되지 않는다).
    밤 경기 2쿼터 실측: 선수들 발 위치로 잡는 경기 영역이 좁아, 공중에 뜬 공·골킥 준비 공·사이드라인 쪽 공을
    버리고 있었다(8:59 헤딩 공을 버려 신발로 튐). 재현 2,069장면에서 직접 검출 +254, 확대 확인 20곳 모두 진짜 공."""
    inside = set(in_play_candidates(balls, persons, frame_h, top_frac=top_frac))
    return [b if b in inside else (b[0], b[1], min(b[2], cap_conf)) for b in balls if b[1] >= top_frac * frame_h]


def drop_weak_at_feet(balls: Sequence[BallCand], persons: Sequence[Tuple[Tuple[float, float, float, float], float]],
                      weak_below: float = 0.15) -> List[BallCand]:
    """신뢰도 weak_below 미만 후보 중 선수 발 자리(상자 아래 20%~아래로 10%)에 있는 것을 버린다.

    밤 경기 2쿼터 실측: 0.07~0.15 후보로 새로 잡힌 점 37개 중 11개가 걷는 선수의 흰 축구화였고 모두 발 자리였다.
    이 규칙을 넣으면 새 점 19개 중 틀림 4개(79% 정확). 강한 후보(발밑 드리블 공)는 그대로 둔다."""
    out = []
    for b in balls:
        if b[2] < weak_below:
            feet = False
            for (x1, y1, x2, y2), _ in persons:
                h, w = y2 - y1, x2 - x1
                if x1 - 0.15 * w <= b[0] <= x2 + 0.15 * w and y2 - 0.2 * h <= b[1] <= y2 + 0.1 * h:
                    feet = True
                    break
            if feet:
                continue
        out.append(b)
    return out


def remove_spikes(pos: List[BallPos], times: Sequence[float], frame_w: float,
                  spike_frac: float = 0.12) -> List[BallPos]:
    """앞뒤 점은 서로 가까운데 가운데만 멀리 튄 점을 제거한다."""
    out = list(pos)
    idx = [i for i, p in enumerate(pos) if p is not None]
    thr = spike_frac * frame_w
    for k in range(1, len(idx) - 1):
        i0, i1, i2 = idx[k - 1], idx[k], idx[k + 1]
        if times[i2] - times[i0] > 1.0:
            continue
        a, b, c = pos[i0], pos[i1], pos[i2]
        dac = ((a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2) ** 0.5
        dab = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        dbc = ((b[0] - c[0]) ** 2 + (b[1] - c[1]) ** 2) ** 0.5
        if dab > thr and dbc > thr and dac < 0.5 * min(dab, dbc):
            out[i1] = None
    return out


def drop_excursions(pos: List[BallPos], times: Sequence[float], frame_w: float, max_len_s: float = 1.5,
                    speed_frac: float = 0.6, ret_ratio: float = 0.5, passes: int = 3) -> List[BallPos]:
    """짧게 딴 곳으로 튀었다가 돌아오는 묶음을 지운다 (remove_spikes는 한 점짜리만 지운다).

    가짜 공(신발·옆에 놓인 공)을 몇 장면 연속으로 잡으면 궤적이 그쪽으로 갔다가 돌아온다 — 밤 경기 2쿼터 실측 18분에 38번.
    묶음으로 들어갈 때와 나올 때 모두 공이 낼 수 없는 속도(화면 폭의 speed_frac배/초 초과)이고,
    묶음을 건너뛴 앞뒤 점은 자연스럽게 이어지면(그 속도의 ret_ratio배 이하) 묶음을 지운다.
    사람이 표시한 121장면 대조: 맞음 98 → 98, 직접 검출의 2.4%만 지워짐 (잃는 진짜 공 없음)."""
    out = list(pos)
    vmax = speed_frac * frame_w

    def speed(i: int, j: int) -> float:
        a, b = out[i], out[j]
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 / max(1e-6, times[j] - times[i])

    for _ in range(passes):
        idx = [i for i, p in enumerate(out) if p is not None]
        bad: List[int] = []
        n = 1
        while n < len(idx) - 1:
            if speed(idx[n - 1], idx[n]) <= vmax:
                n += 1
                continue
            m = n   # 튄 묶음의 끝: 묶음 안에서는 자연스럽게 이어진다
            while m + 1 < len(idx) and times[idx[m + 1]] - times[idx[n]] <= max_len_s and speed(idx[m], idx[m + 1]) <= vmax:
                m += 1
            if m + 1 >= len(idx):
                break
            if speed(idx[m], idx[m + 1]) > vmax and speed(idx[n - 1], idx[m + 1]) <= vmax * ret_ratio:
                bad.extend(idx[n:m + 1])
                n = m + 1
            else:
                n += 1
        if not bad:
            break
        for i in bad:
            out[i] = None
    return out


def interpolate_gaps(pos: List[BallPos], times: Sequence[float], max_gap_s: float = 0.8,
                     max_speed_px_s: Optional[float] = None,
                     cam_centers: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
                     cam_max_gap_s: float = 5.0, cam_follow: float = 0.7,
                     cam_min_shift_px: float = 0.0) -> List[BallPos]:
    """짧은 공백은 직선 보간. max_speed_px_s를 주면 양 끝이 그보다 빨리 이동한 공백(시야 밖으로 나갔다
    다른 곳에서 다시 보인 경우)은 잇지 않는다 — 가려진 공은 보통 거의 제자리에 있다.

    cam_centers(프레임별 화면 중심의 안정화 좌표)를 주면 카메라가 돌아가는 동안 놓친 공도 잇는다.
    사람이 찍는 영상은 카메라가 공을 따라가므로, 공백 동안의 화면 이동을 경로에 cam_follow만큼 더하고
    (cam_max_gap_s까지), 속도 판정도 화면 이동으로 설명되는 만큼은 빼고 한다 — 패스를 따라 화면을
    돌리는 사이 공이 흐려져 안 보인 경우다.
    """
    out = list(pos)
    known = [i for i, p in enumerate(pos) if p is not None]
    for a, b in zip(known, known[1:]):
        if b - a <= 1:
            continue
        gap = times[b] - times[a]
        if gap <= 0:
            continue
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ca = cb = None
        if cam_centers is not None:
            ca, cb = cam_centers[a], cam_centers[b]
        cam_shift = 0.0
        if ca is not None and cb is not None:
            cam_shift = ((cb[0] - ca[0]) ** 2 + (cb[1] - ca[1]) ** 2) ** 0.5
        # 화면이 공백 동안 cam_min_shift_px 넘게 움직였으면 카메라가 공을 따라간 공백으로 본다
        follow = ca is not None and cb is not None and cam_shift > cam_min_shift_px
        if gap > (max(max_gap_s, cam_max_gap_s) if follow else max_gap_s):
            continue
        if max_speed_px_s is not None:
            dx, dy = x1 - x0, y1 - y0
            if follow:
                dx -= cam_follow * (cb[0] - ca[0])
                dy -= cam_follow * (cb[1] - ca[1])
            if (dx * dx + dy * dy) ** 0.5 / gap > max_speed_px_s:
                continue
        for i in range(a + 1, b):
            f = (times[i] - times[a]) / gap
            x, y = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
            c = cam_centers[i] if follow else None
            if c is not None:
                # 직선 경로에서 벗어난 화면 이동만큼 공도 따라 움직였다고 본다 (양 끝에서는 0)
                x += cam_follow * (c[0] - (ca[0] + (cb[0] - ca[0]) * f))
                y += cam_follow * (c[1] - (ca[1] + (cb[1] - ca[1]) * f))
            out[i] = (x, y)
    return out
