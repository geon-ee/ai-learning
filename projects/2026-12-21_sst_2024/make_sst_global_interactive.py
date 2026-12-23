"""2024년 전 세계 해수면 온도(SST) 대화면 인터랙티브 HTML 탐색기 생성 스크립트.

원본 NetCDF 파일은 읽기 전용으로만 열며 수정하지 않습니다.
전 지구 1.0° 해상도(180×360×366일, 약 2,370만 개 값)를
시간차(delta mod 256) + zlib 압축으로 약 6MB 단일 오프라인 HTML에 내장합니다.

주요 기능:
  - 대화면(최대 1760px 폭) 1440×720 고해상도 세계 지도 캔버스
  - 태평양 중심(0°~360°) ↔ 대서양 중심(-180°~180°) 즉시 전환
  - 지역 확대 프리셋: 전 세계, 한반도·동아시아, 북태평양, 북대서양, 인도양, 적도(엘니뇨), 남극해
  - 날짜 선택(달력·슬라이더·이전/다음날·1~12월 바로가기) + 재생/일시정지·속도 조절
  - 보기 모드: 일별 SST, 월평균 SST, 전일 대비 ΔSST, 두 날짜 비교(B−A), 고수온 일수(≥28°C), 연교차
  - 기준 온도 자유 슬라이더(0°C~33°C) + 바다 대비 비율(%) 실시간 계산
  - 팔레트 선택(RdYlBu_r, turbo, viridis) + 부드럽게/격자 선명하게 토글
  - 지도 마우스 오버 좌표·수온 툴팁, 바다 클릭 시 366일 시계열 비교, 육지 클릭 안내
  - 하단 대화면 시계열 그래프 클릭 시 해당 날짜로 이동
"""

import base64
import json
import zlib
from pathlib import Path

import netCDF4 as nc
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-21_sst_2024"
NC_PATH = DATA_DIR / "sst.day.mean.2024.nc"
OUT_HTML = OUT_DIR / "sst_2024_global_interactive.html"

# 1.0° 다운샘플링 (0.25° 원본에서 4칸 간격 → 180×360)
STRIDE = 4

# uint8 인코딩 (0 = 육지/NaN, 1..255 = -2.0..34.0°C)
ENC_MIN = -2.0
ENC_MAX = 34.0
ENC_STEP = (ENC_MAX - ENC_MIN) / 254.0  # 약 0.1417°C

# 기준 비교 지점 (id, 한글명, 위도, 경도 0..360, 색상)
REF_STATIONS = [
    ("east", "동해", 37.5, 130.0, "#1d4ed8"),
    ("west", "서해", 36.0, 125.0, "#059669"),
    ("south", "남해", 34.0, 128.0, "#dc2626"),
    ("busan", "부산 남쪽", 34.625, 129.125, "#ea580c"),
]


def nearest_index(arr: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(arr - target)))


def encode_u8_array(arr: np.ndarray) -> np.ndarray:
    out = np.zeros(arr.shape, dtype=np.uint8)
    valid = ~np.isnan(arr)
    q = np.round((arr[valid] - ENC_MIN) / ENC_STEP) + 1.0
    out[valid] = np.clip(q, 1, 255).astype(np.uint8)
    return out


def compress_delta_b64(u8_3d: np.ndarray) -> str:
    """연속 날짜 간 시간차(delta mod 256) 후 zlib 압축하여 base64 반환."""
    delta = u8_3d.copy()
    delta[1:] = ((u8_3d[1:].astype(np.int16) - u8_3d[:-1].astype(np.int16)) & 0xFF).astype(np.uint8)
    comp = zlib.compress(delta.tobytes(), level=6)
    return base64.b64encode(comp).decode("ascii")


def main() -> None:
    if not NC_PATH.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {NC_PATH}")

    with nc.Dataset(NC_PATH, mode="r") as ds:
        lat_full = np.asarray(ds.variables["lat"][:])
        lon_full = np.asarray(ds.variables["lon"][:])
        time_var = ds.variables["time"]
        dates_raw = nc.num2date(time_var[:], time_var.units)
        date_strs = [f"{d.year:04d}-{d.month:02d}-{d.day:02d}" for d in dates_raw]
        months = np.array([d.month for d in dates_raw], dtype=np.int32)

        sst_var = ds.variables["sst"]

        # 정밀 대표 지점 시계열 (원본 0.25° 격자 기준)
        station_payload = []
        for sid, ko_name, t_lat, t_lon, color in REF_STATIONS:
            i_lat = nearest_index(lat_full, t_lat)
            i_lon = nearest_index(lon_full, t_lon)
            s_raw = np.ma.filled(sst_var[:, i_lat, i_lon], np.nan).astype(np.float64)
            station_payload.append({
                "id": sid,
                "name": ko_name,
                "lat": round(float(lat_full[i_lat]), 3),
                "lon": round(float(lon_full[i_lon]), 3),
                "color": color,
                "values": [round(float(v), 2) if not np.isnan(v) else None for v in s_raw],
            })

        # 전 지구 1.0° (180×360×366) 추출
        lat_sub = lat_full[::STRIDE].astype(np.float64)
        lon_sub = lon_full[::STRIDE].astype(np.float64)
        print(f"전 지구 다운샘플링 읽기 중... ({len(date_strs)}×{len(lat_sub)}×{len(lon_sub)})")
        global_arr = np.ma.filled(sst_var[:, ::STRIDE, ::STRIDE], np.nan).astype(np.float32)

    n_time, n_lat, n_lon = global_arr.shape
    ocean_mask = np.any(~np.isnan(global_arr), axis=0)
    ocean_cells = int(ocean_mask.sum())

    # 날짜별 전 지구 요약 통계
    daily_stats = []
    for t in range(n_time):
        sl = global_arr[t]
        vals = sl[~np.isnan(sl)]
        daily_stats.append([
            round(float(np.mean(vals)), 2),
            round(float(np.min(vals)), 2),
            round(float(np.max(vals)), 2),
            int(np.sum(vals >= 28.0)),
            int(np.sum(vals >= 30.0)),
        ])

    # 월평균 (12×180×360)
    monthly_means = np.full((12, n_lat, n_lon), np.nan, dtype=np.float32)
    for m in range(1, 13):
        with np.errstate(all="ignore"):
            monthly_means[m - 1] = np.nanmean(global_arr[months == m], axis=0)

    # 고수온 일수(≥28°C) 및 연교차 공간 분포
    with np.errstate(all="ignore"):
        hot_days = np.sum(global_arr >= 28.0, axis=0).astype(np.int16)
        hot_days[~ocean_mask] = -1
        c_max = np.nanmax(global_arr, axis=0)
        c_min = np.nanmin(global_arr, axis=0)
        annual_range = (c_max - c_min).astype(np.float32)
        annual_range[~ocean_mask] = -1.0

    # 북마크 (전 지구 극값 및 주요 해역 이벤트)
    max_idx = np.unravel_index(np.nanargmax(global_arr), global_arr.shape)
    east_arr = np.array(station_payload[0]["values"], dtype=np.float64)
    drop_day_idx = int(np.nanargmin(np.diff(east_arr))) + 1
    hot28_arr = np.array([r[3] for r in daily_stats])
    peak_hot_day = int(np.argmax(hot28_arr))

    bookmarks = [
        {"label": f"전 지구 ≥28°C 최고일 ({date_strs[peak_hot_day][5:]})", "idx": peak_hot_day, "region": "world"},
        {"label": f"한반도 동·서해 급락 ({date_strs[drop_day_idx][5:]})", "idx": drop_day_idx, "region": "korea", "mode": "diff"},
        {"label": f"전 지구 최고 수온 ({date_strs[max_idx[0]][5:]}, {float(global_arr[max_idx]):.1f}°C)", "idx": int(max_idx[0]), "region": "world"},
        {"label": "북반구 한여름 (08-15)", "idx": date_strs.index("2024-08-15"), "region": "world"},
        {"label": "북반구 한겨울 (02-15)", "idx": date_strs.index("2024-02-15"), "region": "world"},
    ]

    # 압축 인코딩
    print("시간차(delta) + zlib 압축 중...")
    daily_u8 = encode_u8_array(global_arr)
    daily_b64 = compress_delta_b64(daily_u8)
    monthly_u8 = encode_u8_array(monthly_means)
    monthly_b64 = base64.b64encode(zlib.compress(monthly_u8.tobytes(), level=6)).decode("ascii")
    hot_b64 = base64.b64encode(zlib.compress(hot_days.tobytes(), level=6)).decode("ascii")
    range_b64 = base64.b64encode(zlib.compress(np.round(annual_range * 10).astype(np.int16).tobytes(), level=6)).decode("ascii")

    print(f"압축 완료: daily b64 = {len(daily_b64)/1e6:.2f} MB, monthly b64 = {len(monthly_b64)/1e6:.2f} MB")

    meta = {
        "nTime": int(n_time),
        "nLat": int(n_lat),
        "nLon": int(n_lon),
        "lats": [round(float(v), 2) for v in lat_sub],
        "lons": [round(float(v), 2) for v in lon_sub],
        "dates": date_strs,
        "months": [int(m) for m in months],
        "encMin": ENC_MIN,
        "encStep": ENC_STEP,
        "oceanCells": ocean_cells,
        "dailyStats": daily_stats,
        "stations": station_payload,
        "bookmarks": bookmarks,
        "hotMax": int(hot_days.max()),
        "rangeMax": round(float(annual_range.max()), 1),
    }
    meta_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>2024년 전 세계 SST 대화면 인터랙티브 탐색기</title>
  <style>
    :root {{
      --bg: #0f172a;
      --surface: #1e293b;
      --surface-2: #0f172a;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --border: #334155;
      --accent: #38bdf8;
      --danger: #f87171;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 18px 20px 44px;
      font-family: -apple-system, BlinkMacSystemFont, "Malgun Gothic", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    .container {{
      max-width: 1760px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 14px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{
      margin: 0;
      font-size: 1.6rem;
      letter-spacing: -0.02em;
    }}
    .meta-line {{
      margin: 2px 0 0;
      font-size: 0.88rem;
      color: var(--muted);
    }}
    .nav-links {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }}
    .nav-links a {{
      color: var(--accent);
      text-decoration: none;
      font-size: 0.86rem;
      font-weight: 600;
      padding: 6px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
    }}
    .nav-links a:hover {{
      border-color: var(--accent);
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 18px;
      margin-bottom: 14px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }}
    .controls-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 10px;
    }}
    .btn-group {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }}
    button, select, input[type="date"] {{
      font-family: inherit;
      font-size: 0.85rem;
      padding: 6px 11px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      cursor: pointer;
    }}
    button:hover {{
      border-color: var(--accent);
      background: #172554;
    }}
    button.active {{
      background: #0284c7;
      border-color: #38bdf8;
      color: #fff;
      font-weight: 700;
    }}
    button.bookmark {{
      background: #3f1d24;
      border-color: #7f1d1d;
      color: #fecaca;
      font-size: 0.8rem;
      padding: 5px 10px;
    }}
    button.bookmark:hover {{ background: #5c1f2b; }}
    .timeline-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 8px;
    }}
    .timeline-row input[type="range"] {{
      flex: 1 1 360px;
      min-width: 220px;
      accent-color: var(--accent);
      cursor: pointer;
      height: 8px;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 0.83rem;
      padding: 5px 10px;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: #0f172a;
    }}
    .months-row button {{
      padding: 4px 10px;
      font-size: 0.8rem;
      border-radius: 6px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 11px 14px;
    }}
    .kpi-label {{
      font-size: 0.77rem;
      color: var(--muted);
    }}
    .kpi-val {{
      font-size: 1.38rem;
      font-weight: 700;
      color: var(--accent);
      margin-top: 2px;
    }}
    .kpi-sub {{
      font-size: 0.75rem;
      color: var(--muted);
    }}
    .map-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }}
    #mapCanvas {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 10px;
      border: 1px solid var(--border);
      cursor: crosshair;
      background: #334155;
    }}
    #chartCanvas {{
      width: 100%;
      height: 330px;
      display: block;
      border-radius: 10px;
      border: 1px solid var(--border);
      cursor: pointer;
      background: #0f172a;
    }}
    .legend-bar {{
      display: flex;
      align-items: center;
      gap: 12px;
      margin-top: 10px;
      font-size: 0.84rem;
      color: var(--muted);
    }}
    #cbarCanvas {{
      flex: 1;
      height: 18px;
      border-radius: 5px;
      border: 1px solid var(--border);
    }}
    .series-controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 10px;
      font-size: 0.85rem;
    }}
    .checks {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
    }}
    .checks label {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      cursor: pointer;
    }}
    .swatch {{
      width: 11px;
      height: 11px;
      border-radius: 50%;
      display: inline-block;
    }}
    .picked-info {{
      margin-top: 10px;
      padding: 10px 14px;
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.86rem;
    }}
    .tooltip {{
      position: fixed;
      pointer-events: none;
      background: rgba(2, 6, 23, 0.94);
      border: 1px solid var(--accent);
      color: #f8fafc;
      padding: 7px 10px;
      border-radius: 7px;
      font-size: 0.82rem;
      line-height: 1.4;
      z-index: 99;
      display: none;
      white-space: nowrap;
      box-shadow: 0 6px 18px rgba(0, 0, 0, 0.4);
    }}
    #loadingOverlay {{
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.95);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      z-index: 200;
      font-size: 1.1rem;
      gap: 10px;
    }}
    .hint {{
      font-size: 0.8rem;
      color: var(--muted);
      margin-top: 6px;
    }}
    .compare-box {{
      display: none;
      align-items: center;
      gap: 6px;
      font-size: 0.83rem;
      color: #fde68a;
    }}
    .compare-box.show {{
      display: inline-flex;
    }}
  </style>
</head>
<body>
  <div id="loadingOverlay">
    <div><strong>전 세계 2024년 SST 데이터 압축 해제 중...</strong></div>
    <div style="color:#94a3b8; font-size:0.9rem;">366일 × 180 × 360 (약 2,370만 개 값) · 잠시만 기다려 주세요</div>
  </div>

  <div class="container">
    <header>
      <div>
        <h1>2024년 전 세계 해수면 온도(SST) 대화면 인터랙티브 탐색기</h1>
        <p class="meta-line">원본: sst.day.mean.2024.nc (전 지구 1.0° 격자, {meta['nLat']}×{meta['nLon']}, 366일, 바다 {meta['oceanCells']:,}격자) · 오프라인 단일 파일</p>
      </div>
      <div class="nav-links">
        <a href="sst_2024_interactive.html">한반도 고해상도(0.25°) 탐색기</a>
        <a href="sst_2024_report.html">요약 리포트</a>
      </div>
    </header>

    <section class="card">
      <div class="controls-row">
        <div class="btn-group" id="modeBtns">
          <button data-mode="daily" class="active">일별 SST</button>
          <button data-mode="monthly">월평균 SST</button>
          <button data-mode="diff">전일 대비 ΔSST</button>
          <button data-mode="compare">두 날짜 비교 (B−A)</button>
          <button data-mode="hot">고수온 일수 (≥28°C)</button>
          <button data-mode="range">연교차 (최고−최저)</button>
        </div>

        <div class="btn-group">
          <span class="compare-box" id="compareBox">
            기준일 A: <input type="date" id="baseDatePicker" min="2024-01-01" max="2024-12-31" value="2024-02-15" />
          </span>
          <select id="centerSel" title="지도 중심 경도">
            <option value="pacific" selected>중심: 태평양 (0°~360°)</option>
            <option value="atlantic">중심: 대서양 (-180°~180°)</option>
          </select>
          <select id="cmapSel" title="색상 팔레트">
            <option value="RdYlBu_r" selected>팔레트: RdYlBu_r</option>
            <option value="turbo">팔레트: turbo</option>
            <option value="viridis">팔레트: viridis</option>
          </select>
          <select id="smoothSel" title="렌더링 방식">
            <option value="smooth" selected>그래픽: 부드럽게</option>
            <option value="pixel">그래픽: 격자 선명하게</option>
          </select>
          <label class="pill">
            <input type="checkbox" id="hlEnable" />
            <span>기준 강조</span>
            <input type="range" id="hlSlider" min="0" max="33" step="0.5" value="28" style="width:95px; accent-color:#f87171;" />
            <strong id="hlVal" style="min-width:46px; text-align:right; color:#fca5a5;">28.0°C</strong>
          </label>
        </div>
      </div>

      <div class="timeline-row">
        <button id="playBtn">▶ 재생</button>
        <button id="prevBtn" title="이전 날">◀</button>
        <input id="daySlider" type="range" min="0" max="365" value="115" />
        <button id="nextBtn" title="다음 날">▶</button>
        <input id="datePicker" type="date" min="2024-01-01" max="2024-12-31" value="2024-04-25" />
        <select id="speedSel" title="재생 속도">
          <option value="120">느림</option>
          <option value="55" selected>보통</option>
          <option value="22">빠름</option>
        </select>
      </div>

      <div class="controls-row" style="margin-bottom:0;">
        <div class="btn-group months-row" id="monthsRow"></div>
        <div class="btn-group" id="regionBtns">
          <button data-region="world" class="active">전 세계</button>
          <button data-region="korea">한반도·동아시아</button>
          <button data-region="npac">북태평양</button>
          <button data-region="natl">북대서양</button>
          <button data-region="ind">인도양</button>
          <button data-region="eqpac">적도(엘니뇨)</button>
          <button data-region="socean">남극해</button>
        </div>
      </div>

      <div class="btn-group" id="bookmarkRow" style="margin-top:8px;"></div>
    </section>

    <section class="kpi-grid" id="kpiGrid"></section>

    <section class="card">
      <div class="map-header">
        <div>
          <strong id="mapTitle" style="font-size:1.18rem;">2024-04-25 전 세계 일별 SST</strong>
          <span id="mapSub" style="margin-left:10px; font-size:0.84rem; color:var(--muted);">바다 클릭 → 하단 366일 시계열 추가</span>
        </div>
        <span id="regionLabel" style="font-size:0.84rem; color:var(--accent); font-weight:600;">영역: 전 세계</span>
      </div>
      <canvas id="mapCanvas" width="1440" height="720"></canvas>
      <div class="legend-bar">
        <span id="cbarMin" style="min-width:52px;">-2°C</span>
        <canvas id="cbarCanvas" width="600" height="18"></canvas>
        <span id="cbarMax" style="min-width:52px; text-align:right;">34°C</span>
      </div>
      <div class="hint">※ 지도 위에 마우스를 올리면 정확한 위도·경도·수치를 볼 수 있으며, 전 세계 바다 어디든 클릭하면 아래 그래프에 해당 위치의 1년치 수온이 그려집니다. (육지를 누르면 안내 문구가 표시됩니다.)</div>
    </section>

    <section class="card">
      <div class="series-controls">
        <div class="checks">
          <label><input type="checkbox" id="chkGlobalHot" checked /> <span class="swatch" style="background:#f59e0b;"></span>전 지구 ≥기준온도 바다 비율(%)</label>
          <label><input type="checkbox" id="chkEast" checked /> <span class="swatch" style="background:#3b82f6;"></span>동해</label>
          <label><input type="checkbox" id="chkWest" checked /> <span class="swatch" style="background:#10b981;"></span>서해</label>
          <label><input type="checkbox" id="chkSouth" checked /> <span class="swatch" style="background:#ef4444;"></span>남해</label>
          <label><input type="checkbox" id="chkBusan" /> <span class="swatch" style="background:#fb923c;"></span>부산 남쪽</label>
          <label><input type="checkbox" id="chkPicked" checked /> <span class="swatch" style="background:#c084fc;"></span>클릭 지점</label>
        </div>
        <div class="btn-group" id="chartModeBtns">
          <button data-cmode="sst" class="active">수온 (°C)</button>
          <button data-cmode="diff">일일 변동폭 ΔSST</button>
          <button data-cmode="hotpct">전 지구 ≥기준온도 비율(%)</button>
        </div>
      </div>
      <canvas id="chartCanvas" width="1440" height="330"></canvas>
      <div class="picked-info" id="pickedInfo">
        클릭 지점: 아직 없음 — 위 세계 지도에서 원하는 바다를 클릭해 보세요!
      </div>
      <div class="hint">※ 그래프의 아무 날짜나 클릭하면 위 세계 지도가 즉시 그 날짜로 이동합니다.</div>
    </section>
  </div>

  <div class="tooltip" id="tooltip"></div>

  <script>
    const META = {meta_json};
    const DAILY_B64 = "{daily_b64}";
    const MONTHLY_B64 = "{monthly_b64}";
    const HOT_B64 = "{hot_b64}";
    const RANGE_B64 = "{range_b64}";

    const N_TIME = META.nTime, N_LAT = META.nLat, N_LON = META.nLon;
    const FRAME_SIZE = N_LAT * N_LON;

    let dailyU8, monthlyU8, hotI16, rangeI16;
    let globalHotRatioSeries = new Float32Array(N_TIME);

    async function inflateB64(b64) {{
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const ds = new DecompressionStream("deflate");
      const stream = new Blob([bytes]).stream().pipeThrough(ds);
      const buf = await new Response(stream).arrayBuffer();
      return new Uint8Array(buf);
    }}

    function undoDelta(buf) {{
      for (let t = 1; t < N_TIME; t++) {{
        const cur = t * FRAME_SIZE;
        const prev = cur - FRAME_SIZE;
        for (let i = 0; i < FRAME_SIZE; i++) {{
          buf[cur + i] = (buf[cur + i] + buf[prev + i]) & 0xFF;
        }}
      }}
      return buf;
    }}

    function decodeVal(u8) {{
      return u8 === 0 ? NaN : META.encMin + (u8 - 1) * META.encStep;
    }}

    function lerpColor(stops, t) {{
      t = Math.max(0, Math.min(1, t));
      for (let i = 0; i < stops.length - 1; i++) {{
        const a = stops[i], b = stops[i + 1];
        if (t >= a[0] && t <= b[0]) {{
          const u = (t - a[0]) / (b[0] - a[0]);
          return [
            Math.round(a[1] + (b[1] - a[1]) * u),
            Math.round(a[2] + (b[2] - a[2]) * u),
            Math.round(a[3] + (b[3] - a[3]) * u),
          ];
        }}
      }}
      const last = stops[stops.length - 1];
      return [last[1], last[2], last[3]];
    }}

    const PALETTES = {{
      RdYlBu_r: [
        [0.0, 49, 54, 149], [0.2, 69, 117, 180], [0.4, 171, 217, 233],
        [0.5, 255, 255, 191], [0.65, 253, 174, 97], [0.85, 215, 48, 39], [1.0, 165, 0, 38]
      ],
      turbo: [
        [0.0, 48, 18, 59], [0.2, 40, 188, 235], [0.4, 109, 254, 98],
        [0.6, 251, 185, 56], [0.8, 228, 69, 10], [1.0, 122, 4, 3]
      ],
      viridis: [
        [0.0, 68, 1, 84], [0.25, 59, 82, 139], [0.5, 33, 145, 140],
        [0.75, 94, 201, 98], [1.0, 253, 231, 37]
      ],
      diverging: [
        [0.0, 29, 78, 216], [0.3, 147, 197, 253], [0.5, 241, 245, 249],
        [0.7, 252, 165, 165], [1.0, 185, 28, 28]
      ],
      hot: [
        [0.0, 254, 249, 195], [0.25, 253, 224, 71], [0.55, 249, 115, 22],
        [0.8, 220, 38, 38], [1.0, 127, 29, 29]
      ],
      range: [
        [0.0, 252, 253, 191], [0.3, 254, 176, 120], [0.6, 183, 55, 121],
        [0.85, 81, 18, 124], [1.0, 0, 0, 4]
      ]
    }};

    const REGIONS = {{
      world:  {{ name: "전 세계",         latMin: -90, latMax: 90,  lonMin: 0,   lonMax: 360 }},
      korea:  {{ name: "한반도·동아시아", latMin: 20,  latMax: 52,  lonMin: 110, lonMax: 150 }},
      npac:   {{ name: "북태평양",        latMin: 0,   latMax: 65,  lonMin: 115, lonMax: 260 }},
      natl:   {{ name: "북대서양",        latMin: 0,   latMax: 72,  lonMin: 260, lonMax: 360, center: "atlantic" }},
      ind:    {{ name: "인도양",          latMin: -45, latMax: 30,  lonMin: 30,  lonMax: 120 }},
      eqpac:  {{ name: "적도(엘니뇨)",    latMin: -25, latMax: 25,  lonMin: 120, lonMax: 290 }},
      socean: {{ name: "남극해",          latMin: -85, latMax: -30, lonMin: 0,   lonMax: 360 }},
    }};

    const state = {{
      mode: "daily",        // daily | monthly | diff | compare | hot | range
      chartMode: "sst",     // sst | diff | hotpct
      dayIdx: 115,          // 2024-04-25 (전 지구 >=28°C 최고일)
      baseIdx: 45,          // 2024-02-15
      center: "pacific",    // pacific (0..360) | atlantic (-180..180)
      region: "world",
      cmap: "RdYlBu_r",
      smooth: true,
      hlEnabled: false,
      hlThreshold: 28.0,
      playing: false,
      timer: null,
      picked: null,
    }};

    const mapCanvas = document.getElementById("mapCanvas");
    const mctx = mapCanvas.getContext("2d");
    const chartCanvas = document.getElementById("chartCanvas");
    const cctx = chartCanvas.getContext("2d");
    const cbarCanvas = document.getElementById("cbarCanvas");
    const bctx = cbarCanvas.getContext("2d");
    const tooltip = document.getElementById("tooltip");

    const MAP_PAD = {{ l: 58, r: 16, t: 14, b: 34 }};
    const CHART_PAD = {{ l: 56, r: 18, t: 18, b: 32 }};

    function getMapBox() {{
      return {{
        x: MAP_PAD.l,
        y: MAP_PAD.t,
        w: mapCanvas.width - MAP_PAD.l - MAP_PAD.r,
        h: mapCanvas.height - MAP_PAD.t - MAP_PAD.b,
      }};
    }}

    function getChartBox() {{
      return {{
        x: CHART_PAD.l,
        y: CHART_PAD.t,
        w: chartCanvas.width - CHART_PAD.l - CHART_PAD.r,
        h: chartCanvas.height - CHART_PAD.t - CHART_PAD.b,
      }};
    }}

    // 화면 표시용 경도 변환
    function displayLon(lon360) {{
      if (state.center === "atlantic" && lon360 >= 180) return lon360 - 360;
      return lon360;
    }}

    function getViewBounds() {{
      const reg = REGIONS[state.region];
      if (state.region === "world") {{
        return state.center === "atlantic"
          ? {{ latMin: -90, latMax: 90, lonMin: -180, lonMax: 180 }}
          : {{ latMin: -90, latMax: 90, lonMin: 0, lonMax: 360 }};
      }}
      if (state.region === "natl") {{
        return {{ latMin: 0, latMax: 72, lonMin: -100, lonMax: 20 }};
      }}
      return {{ latMin: reg.latMin, latMax: reg.latMax, lonMin: reg.lonMin, lonMax: reg.lonMax }};
    }}

    function getCellValue(iLat, iLon) {{
      const pos = iLat * N_LON + iLon;
      if (state.mode === "daily") {{
        return decodeVal(dailyU8[state.dayIdx * FRAME_SIZE + pos]);
      }} else if (state.mode === "monthly") {{
        const m = META.months[state.dayIdx] - 1;
        return decodeVal(monthlyU8[m * FRAME_SIZE + pos]);
      }} else if (state.mode === "diff") {{
        if (state.dayIdx === 0) return NaN;
        const a = decodeVal(dailyU8[state.dayIdx * FRAME_SIZE + pos]);
        const b = decodeVal(dailyU8[(state.dayIdx - 1) * FRAME_SIZE + pos]);
        return (isNaN(a) || isNaN(b)) ? NaN : (a - b);
      }} else if (state.mode === "compare") {{
        const cur = decodeVal(dailyU8[state.dayIdx * FRAME_SIZE + pos]);
        const base = decodeVal(dailyU8[state.baseIdx * FRAME_SIZE + pos]);
        return (isNaN(cur) || isNaN(base)) ? NaN : (cur - base);
      }} else if (state.mode === "hot") {{
        const v = hotI16[pos];
        return v < 0 ? NaN : v;
      }} else {{
        const v = rangeI16[pos];
        return v < 0 ? NaN : v / 10.0;
      }}
    }}

    function getModeScale() {{
      if (state.mode === "diff") return {{ vmin: -2.0, vmax: 2.0, pal: PALETTES.diverging, unit: "°C/일" }};
      if (state.mode === "compare") return {{ vmin: -12.0, vmax: 12.0, pal: PALETTES.diverging, unit: "°C" }};
      if (state.mode === "hot") return {{ vmin: 0, vmax: META.hotMax, pal: PALETTES.hot, unit: "일" }};
      if (state.mode === "range") return {{ vmin: 0, vmax: META.rangeMax, pal: PALETTES.range, unit: "°C" }};
      return {{ vmin: -2, vmax: 34, pal: PALETTES[state.cmap], unit: "°C" }};
    }}

    function recomputeGlobalHotSeries() {{
      const thrByte = Math.max(1, Math.min(255, Math.round((state.hlThreshold - META.encMin) / META.encStep) + 1));
      for (let t = 0; t < N_TIME; t++) {{
        const off = t * FRAME_SIZE;
        let cnt = 0;
        for (let i = 0; i < FRAME_SIZE; i++) {{
          if (dailyU8[off + i] >= thrByte) cnt++;
        }}
        globalHotRatioSeries[t] = (cnt / META.oceanCells) * 100.0;
      }}
    }}

    function renderColorbar() {{
      const {{ vmin, vmax, pal, unit }} = getModeScale();
      const w = cbarCanvas.width, h = cbarCanvas.height;
      const img = bctx.createImageData(w, h);
      for (let x = 0; x < w; x++) {{
        const rgb = lerpColor(pal, x / (w - 1));
        for (let y = 0; y < h; y++) {{
          const i = (y * w + x) * 4;
          img.data[i] = rgb[0]; img.data[i + 1] = rgb[1]; img.data[i + 2] = rgb[2]; img.data[i + 3] = 255;
        }}
      }}
      bctx.putImageData(img, 0, 0);
      document.getElementById("cbarMin").textContent = `${{vmin}}${{unit}}`;
      document.getElementById("cbarMax").textContent = `${{vmax}}${{unit}}`;
    }}

    const offCanvas = document.createElement("canvas");
    offCanvas.width = N_LON;
    offCanvas.height = N_LAT;
    const octx = offCanvas.getContext("2d");
    const offImg = octx.createImageData(N_LON, N_LAT);

    function renderMap() {{
      const box = getMapBox();
      const {{ vmin, vmax, pal }} = getModeScale();
      const hl = state.hlEnabled ? state.hlThreshold : null;
      const shift = state.center === "atlantic" ? N_LON / 2 : 0;

      // 오프스크린 전 지구 이미지 생성
      for (let iLat = 0; iLat < N_LAT; iLat++) {{
        const py = N_LAT - 1 - iLat;
        for (let sx = 0; sx < N_LON; sx++) {{
          const iLon = (sx + shift) % N_LON;
          const v = getCellValue(iLat, iLon);
          const idx = (py * N_LON + sx) * 4;
          if (isNaN(v)) {{
            offImg.data[idx] = 51; offImg.data[idx + 1] = 65; offImg.data[idx + 2] = 85; offImg.data[idx + 3] = 255;
          }} else {{
            const t = (v - vmin) / (vmax - vmin);
            let rgb = lerpColor(pal, t);
            if (hl !== null && (state.mode === "daily" || state.mode === "monthly")) {{
              if (v >= hl) {{
                rgb = [Math.min(255, rgb[0] + 25), Math.max(0, rgb[1] - 45), Math.min(255, rgb[2] + 95)];
              }} else {{
                rgb = [
                  Math.round(rgb[0] * 0.35 + 25),
                  Math.round(rgb[1] * 0.35 + 32),
                  Math.round(rgb[2] * 0.35 + 48),
                ];
              }}
            }}
            offImg.data[idx] = rgb[0]; offImg.data[idx + 1] = rgb[1]; offImg.data[idx + 2] = rgb[2]; offImg.data[idx + 3] = 255;
          }}
        }}
      }}
      octx.putImageData(offImg, 0, 0);

      // 뷰포트 크롭 계산
      const vb = getViewBounds();
      const baseLon0 = state.center === "atlantic" ? -180 : 0;
      const sx0 = ((vb.lonMin - baseLon0) / 360) * N_LON;
      const sx1 = ((vb.lonMax - baseLon0) / 360) * N_LON;
      const sy0 = ((90 - vb.latMax) / 180) * N_LAT;
      const sy1 = ((90 - vb.latMin) / 180) * N_LAT;

      mctx.clearRect(0, 0, mapCanvas.width, mapCanvas.height);
      mctx.fillStyle = "#0f172a";
      mctx.fillRect(0, 0, mapCanvas.width, mapCanvas.height);

      mctx.imageSmoothingEnabled = state.smooth;
      mctx.drawImage(offCanvas, sx0, sy0, sx1 - sx0, sy1 - sy0, box.x, box.y, box.w, box.h);

      // 경위도 격자 및 축 라벨
      const lonSpan = vb.lonMax - vb.lonMin;
      const latSpan = vb.latMax - vb.latMin;
      const lonStep = lonSpan > 200 ? 30 : (lonSpan > 80 ? 20 : 10);
      const latStep = latSpan > 100 ? 30 : (latSpan > 50 ? 15 : 10);

      mctx.strokeStyle = "rgba(241,245,249,0.22)";
      mctx.lineWidth = 0.8;
      mctx.font = "13px sans-serif";
      mctx.fillStyle = "#cbd5e1";

      mctx.textAlign = "center";
      for (let lo = Math.ceil(vb.lonMin / lonStep) * lonStep; lo <= vb.lonMax; lo += lonStep) {{
        const x = box.x + ((lo - vb.lonMin) / lonSpan) * box.w;
        mctx.beginPath(); mctx.moveTo(x, box.y); mctx.lineTo(x, box.y + box.h); mctx.stroke();
        let lbl = lo === 0 ? "0°" : (lo > 180 ? `${{360 - lo}}°W` : (lo < 0 ? `${{-lo}}°W` : (lo === 180 ? "180°" : `${{lo}}°E`)));
        mctx.fillText(lbl, x, box.y + box.h + 21);
      }}

      mctx.textAlign = "right";
      for (let la = Math.ceil(vb.latMin / latStep) * latStep; la <= vb.latMax; la += latStep) {{
        const y = box.y + ((vb.latMax - la) / latSpan) * box.h;
        mctx.beginPath(); mctx.moveTo(box.x, y); mctx.lineTo(box.x + box.w, y); mctx.stroke();
        let lbl = la === 0 ? "0°" : (la > 0 ? `${{la}}°N` : `${{-la}}°S`);
        mctx.fillText(lbl, box.x - 8, y + 5);
      }}

      // 적도선 강조
      if (vb.latMin < 0 && vb.latMax > 0) {{
        const ey = box.y + ((vb.latMax - 0) / latSpan) * box.h;
        mctx.strokeStyle = "rgba(251,191,36,0.45)";
        mctx.lineWidth = 1.2;
        mctx.beginPath(); mctx.moveTo(box.x, ey); mctx.lineTo(box.x + box.w, ey); mctx.stroke();
      }}

      mctx.strokeStyle = "#475569";
      mctx.lineWidth = 1.2;
      mctx.strokeRect(box.x, box.y, box.w, box.h);

      // 좌표 → 캔버스 픽셀 헬퍼
      function toXY(lat, lon360) {{
        let dl = lon360;
        if (state.center === "atlantic" && dl >= 180) dl -= 360;
        if (dl < vb.lonMin || dl > vb.lonMax || lat < vb.latMin || lat > vb.latMax) return null;
        return [
          box.x + ((dl - vb.lonMin) / lonSpan) * box.w,
          box.y + ((vb.latMax - lat) / latSpan) * box.h,
        ];
      }}

      // 한반도 대표 지점 표시
      for (const st of META.stations) {{
        if (st.id === "busan") continue;
        const p = toXY(st.lat, st.lon);
        if (!p) continue;
        mctx.beginPath(); mctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
        mctx.fillStyle = st.color; mctx.fill();
        mctx.lineWidth = 1.5; mctx.strokeStyle = "#fff"; mctx.stroke();
      }}

      // 클릭한 지점 마커
      if (state.picked) {{
        const p = toXY(META.lats[state.picked.iLat], META.lons[state.picked.iLon]);
        if (p) {{
          mctx.beginPath(); mctx.arc(p[0], p[1], 8, 0, Math.PI * 2);
          mctx.fillStyle = "#c084fc"; mctx.fill();
          mctx.lineWidth = 2.5; mctx.strokeStyle = "#fff"; mctx.stroke();
        }}
      }}

      const dStr = META.dates[state.dayIdx];
      const bStr = META.dates[state.baseIdx];
      const mNum = META.months[state.dayIdx];
      const titles = {{
        daily: `${{dStr}} 전 세계 일별 SST`,
        monthly: `2024년 ${{mNum}}월 전 세계 월평균 SST`,
        diff: state.dayIdx === 0 ? `${{dStr}} (전일 없음)` : `${{META.dates[state.dayIdx - 1]}} → ${{dStr}} 전일 대비 ΔSST`,
        compare: `${{dStr}} − ${{bStr}} 수온 변화량 (B − A)`,
        hot: `2024년 전 세계 고수온 일수 (SST ≥ 28°C)`,
        range: `2024년 전 세계 연교차 (일별 최고 − 최저)`,
      }};
      document.getElementById("mapTitle").textContent = titles[state.mode];
      document.getElementById("regionLabel").textContent = `영역: ${{REGIONS[state.region].name}}`;
      renderColorbar();
    }}

    function renderKPIs() {{
      const dIdx = state.dayIdx;
      const dStr = META.dates[dIdx];
      const [mean, mn, mx, hot28, hot30] = META.dailyStats[dIdx];
      const thrPct = globalHotRatioSeries[dIdx].toFixed(2);
      const hot28Pct = ((hot28 / META.oceanCells) * 100).toFixed(2);
      const hot30Pct = ((hot30 / META.oceanCells) * 100).toFixed(2);

      const stCards = META.stations.slice(0, 3).map(st => {{
        const v = st.values[dIdx];
        const prev = dIdx > 0 ? st.values[dIdx - 1] : null;
        const diff = (v !== null && prev !== null) ? (v - prev) : null;
        const dTxt = diff === null ? "-" : `${{diff >= 0 ? "+" : ""}}${{diff.toFixed(2)}}°C`;
        return `<div class="kpi">
          <div class="kpi-label">${{st.name}} 대표 지점</div>
          <div class="kpi-val" style="color:${{st.color}}">${{v === null ? "-" : v.toFixed(2) + "°C"}}</div>
          <div class="kpi-sub">전일 대비 ${{dTxt}}</div>
        </div>`;
      }}).join("");

      document.getElementById("kpiGrid").innerHTML = `
        <div class="kpi">
          <div class="kpi-label">선택 날짜</div>
          <div class="kpi-val">${{dStr}}</div>
          <div class="kpi-sub">${{dIdx + 1}} / 366일째</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">전 지구 바다 평균</div>
          <div class="kpi-val">${{mean.toFixed(2)}}°C</div>
          <div class="kpi-sub">최저 ${{mn.toFixed(1)}}°C / 최고 ${{mx.toFixed(1)}}°C</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">≥${{state.hlThreshold.toFixed(1)}}°C 전 지구 비율</div>
          <div class="kpi-val" style="color:#fbbf24;">${{thrPct}}%</div>
          <div class="kpi-sub">≥28°C: ${{hot28Pct}}% · ≥30°C: ${{hot30Pct}}%</div>
        </div>
        ${{stCards}}
      `;
    }}

    function computePickedSeries(iLat, iLon) {{
      const pos = iLat * N_LON + iLon;
      const arr = [];
      for (let t = 0; t < N_TIME; t++) {{
        const v = decodeVal(dailyU8[t * FRAME_SIZE + pos]);
        arr.push(isNaN(v) ? null : Number(v.toFixed(2)));
      }}
      return arr;
    }}

    function updatePickedInfo() {{
      const el = document.getElementById("pickedInfo");
      if (!state.picked) {{
        el.textContent = "클릭 지점: 아직 없음 — 위 세계 지도에서 원하는 바다를 클릭해 보세요!";
        return;
      }}
      const {{ iLat, iLon, series }} = state.picked;
      const lat = META.lats[iLat], lon = META.lons[iLon];
      const latStr = lat >= 0 ? `${{lat.toFixed(2)}}°N` : `${{(-lat).toFixed(2)}}°S`;
      const lonStr = lon <= 180 ? `${{lon.toFixed(2)}}°E` : `${{(360 - lon).toFixed(2)}}°W`;
      const valid = series.filter(v => v !== null);
      const mean = valid.reduce((a, b) => a + b, 0) / valid.length;
      const mn = Math.min(...valid), mx = Math.max(...valid);
      const mnIdx = series.indexOf(mn), mxIdx = series.indexOf(mx);
      const hot28 = valid.filter(v => v >= 28).length;
      const cur = series[state.dayIdx];
      el.innerHTML = `
        <strong style="color:#c084fc;">클릭 지점 (${{latStr}}, ${{lonStr}})</strong> ·
        선택일: <strong>${{cur !== null ? cur.toFixed(2) + "°C" : "-"}}</strong> ·
        연평균: <strong>${{mean.toFixed(2)}}°C</strong> ·
        최저: <strong>${{mn.toFixed(2)}}°C</strong> (${{META.dates[mnIdx].slice(5)}}) ·
        최고: <strong>${{mx.toFixed(2)}}°C</strong> (${{META.dates[mxIdx].slice(5)}}) ·
        ≥28°C: <strong>${{hot28}}일</strong> ·
        연교차: <strong>${{(mx - mn).toFixed(2)}}°C</strong>
      `;
    }}

    function renderChart() {{
      const box = getChartBox();
      cctx.clearRect(0, 0, chartCanvas.width, chartCanvas.height);
      cctx.fillStyle = "#0f172a";
      cctx.fillRect(0, 0, chartCanvas.width, chartCanvas.height);

      const xAt = t => box.x + (t / (N_TIME - 1)) * box.w;
      const cm = state.chartMode;

      // 전 지구 비율 전용 모드
      if (cm === "hotpct") {{
        let mn = Math.floor(Math.min(...globalHotRatioSeries));
        let mx = Math.ceil(Math.max(...globalHotRatioSeries) + 1);
        if (mx <= mn) mx = mn + 5;
        const yAt = v => box.y + box.h - ((v - mn) / (mx - mn)) * box.h;

        drawChartAxes(box, xAt, yAt, mn, mx, Math.max(1, Math.round((mx - mn) / 5)), "%");
        cctx.strokeStyle = "#fbbf24";
        cctx.lineWidth = 2.6;
        cctx.beginPath();
        for (let t = 0; t < N_TIME; t++) {{
          const x = xAt(t), y = yAt(globalHotRatioSeries[t]);
          if (t === 0) cctx.moveTo(x, y); else cctx.lineTo(x, y);
        }}
        cctx.stroke();

        const sx = xAt(state.dayIdx), sy = yAt(globalHotRatioSeries[state.dayIdx]);
        drawSelectedMarker(box, sx, sy, "#fbbf24");
        return;
      }}

      const isDiff = cm === "diff";
      const lines = [];
      if (document.getElementById("chkEast").checked) lines.push(META.stations[0]);
      if (document.getElementById("chkWest").checked) lines.push(META.stations[1]);
      if (document.getElementById("chkSouth").checked) lines.push(META.stations[2]);
      if (document.getElementById("chkBusan").checked) lines.push(META.stations[3]);
      if (document.getElementById("chkPicked").checked && state.picked) {{
        lines.push({{ name: "클릭 지점", color: "#c084fc", values: state.picked.series }});
      }}

      const drawLines = lines.map(l => {{
        if (!isDiff) return {{ ...l, vals: l.values }};
        const d = [null];
        for (let t = 1; t < N_TIME; t++) {{
          const a = l.values[t], b = l.values[t - 1];
          d.push((a === null || b === null) ? null : a - b);
        }}
        return {{ ...l, vals: d }};
      }});

      const vmin = isDiff ? -2.4 : -2;
      const vmax = isDiff ? 1.6 : 34;
      const yAt = v => box.y + box.h - ((v - vmin) / (vmax - vmin)) * box.h;

      drawChartAxes(box, xAt, yAt, vmin, vmax, isDiff ? 0.5 : 5, isDiff ? "" : "°");

      // 기준선
      const refY = isDiff ? yAt(0) : yAt(state.hlThreshold);
      cctx.save();
      cctx.setLineDash([6, 5]);
      cctx.strokeStyle = isDiff ? "#64748b" : "#f97316";
      cctx.lineWidth = 1.2;
      cctx.beginPath(); cctx.moveTo(box.x, refY); cctx.lineTo(box.x + box.w, refY); cctx.stroke();
      cctx.restore();

      const selX = xAt(state.dayIdx);
      cctx.strokeStyle = "rgba(248,250,252,0.45)";
      cctx.lineWidth = 1.4;
      cctx.beginPath(); cctx.moveTo(selX, box.y); cctx.lineTo(selX, box.y + box.h); cctx.stroke();

      for (const s of drawLines) {{
        cctx.strokeStyle = s.color;
        cctx.lineWidth = s.name === "클릭 지점" ? 2.8 : 2.0;
        cctx.beginPath();
        let started = false;
        for (let t = 0; t < N_TIME; t++) {{
          const v = s.vals[t];
          if (v === null || isNaN(v)) {{ started = false; continue; }}
          const x = xAt(t), y = yAt(v);
          if (!started) {{ cctx.moveTo(x, y); started = true; }} else cctx.lineTo(x, y);
        }}
        cctx.stroke();

        const cv = s.vals[state.dayIdx];
        if (cv !== null && !isNaN(cv)) {{
          cctx.beginPath(); cctx.arc(selX, yAt(cv), 5, 0, Math.PI * 2);
          cctx.fillStyle = s.color; cctx.fill();
          cctx.strokeStyle = "#fff"; cctx.lineWidth = 1.5; cctx.stroke();
        }}
      }}
    }}

    function drawChartAxes(box, xAt, yAt, vmin, vmax, yStep, unit) {{
      cctx.strokeStyle = "#1e293b";
      cctx.lineWidth = 1;
      cctx.font = "12px sans-serif";
      cctx.fillStyle = "#94a3b8";
      cctx.textAlign = "right";
      for (let yv = Math.ceil(vmin / yStep) * yStep; yv <= vmax; yv += yStep) {{
        const y = yAt(yv);
        cctx.beginPath(); cctx.moveTo(box.x, y); cctx.lineTo(box.x + box.w, y); cctx.stroke();
        cctx.fillText(`${{Number.isInteger(yStep) ? yv : yv.toFixed(1)}}${{unit}}`, box.x - 8, y + 4);
      }}
      cctx.textAlign = "center";
      for (let m = 1; m <= 12; m++) {{
        const idx = META.months.indexOf(m);
        if (idx >= 0) {{
          const x = xAt(idx);
          cctx.beginPath(); cctx.moveTo(x, box.y); cctx.lineTo(x, box.y + box.h);
          cctx.strokeStyle = "#1e293b"; cctx.stroke();
          cctx.fillStyle = "#94a3b8";
          cctx.fillText(`${{m}}월`, x + 28, box.y + box.h + 20);
        }}
      }}
      cctx.strokeStyle = "#475569";
      cctx.lineWidth = 1;
      cctx.strokeRect(box.x, box.y, box.w, box.h);
    }}

    function drawSelectedMarker(box, sx, sy, color) {{
      cctx.strokeStyle = "rgba(248,250,252,0.5)";
      cctx.lineWidth = 1.4;
      cctx.beginPath(); cctx.moveTo(sx, box.y); cctx.lineTo(sx, box.y + box.h); cctx.stroke();
      cctx.beginPath(); cctx.arc(sx, sy, 6, 0, Math.PI * 2);
      cctx.fillStyle = color; cctx.fill();
      cctx.strokeStyle = "#fff"; cctx.lineWidth = 1.6; cctx.stroke();
    }}

    function syncControls() {{
      document.getElementById("daySlider").value = state.dayIdx;
      document.getElementById("datePicker").value = META.dates[state.dayIdx];
      document.getElementById("baseDatePicker").value = META.dates[state.baseIdx];
      document.getElementById("compareBox").classList.toggle("show", state.mode === "compare");
      const curM = META.months[state.dayIdx];
      document.querySelectorAll("#monthsRow button").forEach(b => {{
        b.classList.toggle("active", Number(b.dataset.m) === curM);
      }});
      document.querySelectorAll("#regionBtns button").forEach(b => {{
        b.classList.toggle("active", b.dataset.region === state.region);
      }});
      document.getElementById("centerSel").value = state.center;
    }}

    function renderAll() {{
      syncControls();
      renderKPIs();
      renderMap();
      renderChart();
      updatePickedInfo();
    }}

    function setDay(idx) {{
      state.dayIdx = Math.max(0, Math.min(N_TIME - 1, idx));
      renderAll();
    }}

    function togglePlay() {{
      state.playing = !state.playing;
      const btn = document.getElementById("playBtn");
      if (state.playing) {{
        btn.textContent = "⏸ 일시정지";
        btn.classList.add("active");
        const stepMs = Number(document.getElementById("speedSel").value);
        state.timer = setInterval(() => {{
          state.dayIdx = (state.dayIdx + 1) % N_TIME;
          renderAll();
        }}, stepMs);
      }} else {{
        btn.textContent = "▶ 재생";
        btn.classList.remove("active");
        clearInterval(state.timer);
        state.timer = null;
      }}
    }}

    function eventToLatLon(e) {{
      const rect = mapCanvas.getBoundingClientRect();
      const cx = (e.clientX - rect.left) * (mapCanvas.width / rect.width);
      const cy = (e.clientY - rect.top) * (mapCanvas.height / rect.height);
      const box = getMapBox();
      if (cx < box.x || cx > box.x + box.w || cy < box.y || cy > box.y + box.h) return null;
      const vb = getViewBounds();
      const dispLon = vb.lonMin + ((cx - box.x) / box.w) * (vb.lonMax - vb.lonMin);
      const lat = vb.latMax - ((cy - box.y) / box.h) * (vb.latMax - vb.latMin);
      let lon360 = dispLon;
      if (lon360 < 0) lon360 += 360;
      lon360 = lon360 % 360;
      const iLat = Math.max(0, Math.min(N_LAT - 1, Math.round((lat - META.lats[0]) / (META.lats[1] - META.lats[0]))));
      const iLon = Math.max(0, Math.min(N_LON - 1, Math.round((lon360 - META.lons[0]) / (META.lons[1] - META.lons[0]))));
      return {{ iLat, iLon }};
    }}

    function setupUI() {{
      const monthsRow = document.getElementById("monthsRow");
      for (let m = 1; m <= 12; m++) {{
        const btn = document.createElement("button");
        btn.textContent = `${{m}}월`;
        btn.dataset.m = String(m);
        btn.addEventListener("click", () => {{
          const idx = META.months.indexOf(m);
          if (idx >= 0) setDay(Math.min(N_TIME - 1, idx + 14));
        }});
        monthsRow.appendChild(btn);
      }}

      const bookmarkRow = document.getElementById("bookmarkRow");
      for (const bm of META.bookmarks) {{
        const btn = document.createElement("button");
        btn.className = "bookmark";
        btn.textContent = "★ " + bm.label;
        btn.addEventListener("click", () => {{
          state.dayIdx = bm.idx;
          if (bm.region) state.region = bm.region;
          if (bm.mode) state.mode = bm.mode;
          else if (state.mode !== "daily" && state.mode !== "monthly") state.mode = "daily";
          document.querySelectorAll("#modeBtns button").forEach(b => b.classList.toggle("active", b.dataset.mode === state.mode));
          renderAll();
        }});
        bookmarkRow.appendChild(btn);
      }}

      document.querySelectorAll("#modeBtns button").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.mode = btn.dataset.mode;
          document.querySelectorAll("#modeBtns button").forEach(b => b.classList.toggle("active", b === btn));
          syncControls();
          renderMap();
        }});
      }});

      document.querySelectorAll("#chartModeBtns button").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.chartMode = btn.dataset.cmode;
          document.querySelectorAll("#chartModeBtns button").forEach(b => b.classList.toggle("active", b === btn));
          renderChart();
        }});
      }});

      document.querySelectorAll("#regionBtns button").forEach(btn => {{
        btn.addEventListener("click", () => {{
          const r = btn.dataset.region;
          state.region = r;
          if (REGIONS[r].center) state.center = REGIONS[r].center;
          syncControls();
          renderMap();
        }});
      }});

      document.getElementById("centerSel").addEventListener("change", e => {{
        state.center = e.target.value;
        state.region = "world";
        syncControls();
        renderMap();
      }});
      document.getElementById("cmapSel").addEventListener("change", e => {{
        state.cmap = e.target.value;
        renderMap();
      }});
      document.getElementById("smoothSel").addEventListener("change", e => {{
        state.smooth = e.target.value === "smooth";
        renderMap();
      }});
      document.getElementById("hlEnable").addEventListener("change", e => {{
        state.hlEnabled = e.target.checked;
        renderMap();
      }});
      document.getElementById("hlSlider").addEventListener("input", e => {{
        state.hlThreshold = Number(e.target.value);
        document.getElementById("hlVal").textContent = `${{state.hlThreshold.toFixed(1)}}°C`;
        recomputeGlobalHotSeries();
        renderKPIs();
        renderMap();
        renderChart();
      }});
      document.getElementById("playBtn").addEventListener("click", togglePlay);
      document.getElementById("prevBtn").addEventListener("click", () => setDay(state.dayIdx - 1));
      document.getElementById("nextBtn").addEventListener("click", () => setDay(state.dayIdx + 1));
      document.getElementById("daySlider").addEventListener("input", e => setDay(Number(e.target.value)));
      document.getElementById("datePicker").addEventListener("change", e => {{
        const idx = META.dates.indexOf(e.target.value);
        if (idx >= 0) setDay(idx);
      }});
      document.getElementById("baseDatePicker").addEventListener("change", e => {{
        const idx = META.dates.indexOf(e.target.value);
        if (idx >= 0) {{ state.baseIdx = idx; renderMap(); }}
      }});
      document.getElementById("speedSel").addEventListener("change", () => {{
        if (state.playing) {{ togglePlay(); togglePlay(); }}
      }});
      ["chkGlobalHot", "chkEast", "chkWest", "chkSouth", "chkBusan", "chkPicked"].forEach(id => {{
        document.getElementById(id).addEventListener("change", renderChart);
      }});

      mapCanvas.addEventListener("mousemove", e => {{
        const cell = eventToLatLon(e);
        if (!cell) {{ tooltip.style.display = "none"; return; }}
        const v = getCellValue(cell.iLat, cell.iLon);
        const lat = META.lats[cell.iLat], lon = META.lons[cell.iLon];
        const latStr = lat >= 0 ? `${{lat.toFixed(1)}}°N` : `${{(-lat).toFixed(1)}}°S`;
        const lonStr = lon <= 180 ? `${{lon.toFixed(1)}}°E` : `${{(360 - lon).toFixed(1)}}°W`;
        const unit = state.mode === "hot" ? "일" : (state.mode === "diff" ? "°C/일" : "°C");
        let valTxt;
        if (isNaN(v)) valTxt = "육지(자료 없음)";
        else if (state.mode === "hot") valTxt = `${{v}}${{unit}}`;
        else if ((state.mode === "diff" || state.mode === "compare") && v >= 0) valTxt = `+${{v.toFixed(2)}}${{unit}}`;
        else valTxt = `${{v.toFixed(2)}}${{unit}}`;
        tooltip.style.display = "block";
        tooltip.style.left = `${{e.clientX + 14}}px`;
        tooltip.style.top = `${{e.clientY + 14}}px`;
        tooltip.innerHTML = `${{latStr}}, ${{lonStr}}<br/><strong>${{valTxt}}</strong>`;
      }});
      mapCanvas.addEventListener("mouseleave", () => {{ tooltip.style.display = "none"; }});

      mapCanvas.addEventListener("click", e => {{
        const cell = eventToLatLon(e);
        if (!cell) return;
        const series = computePickedSeries(cell.iLat, cell.iLon);
        if (series.every(v => v === null)) {{
          const lat = META.lats[cell.iLat], lon = META.lons[cell.iLon];
          document.getElementById("pickedInfo").innerHTML =
            `<strong>육지(자료 없음)</strong> — (${{lat.toFixed(1)}}°, ${{lon.toFixed(1)}}°)는 육지 격자여서 수온 시계열이 없습니다.`;
          return;
        }}
        state.picked = {{ iLat: cell.iLat, iLon: cell.iLon, series }};
        document.getElementById("chkPicked").checked = true;
        if (state.chartMode === "hotpct") {{
          state.chartMode = "sst";
          document.querySelectorAll("#chartModeBtns button").forEach(b => b.classList.toggle("active", b.dataset.cmode === "sst"));
        }}
        renderAll();
      }});

      chartCanvas.addEventListener("click", e => {{
        const rect = chartCanvas.getBoundingClientRect();
        const cx = (e.clientX - rect.left) * (chartCanvas.width / rect.width);
        const box = getChartBox();
        if (cx < box.x || cx > box.x + box.w) return;
        const idx = Math.round(((cx - box.x) / box.w) * (N_TIME - 1));
        setDay(idx);
      }});
    }}

    (async function init() {{
      try {{
        const [dRaw, mRaw, hRaw, rRaw] = await Promise.all([
          inflateB64(DAILY_B64),
          inflateB64(MONTHLY_B64),
          inflateB64(HOT_B64),
          inflateB64(RANGE_B64),
        ]);
        dailyU8 = undoDelta(dRaw);
        monthlyU8 = mRaw;
        hotI16 = new Int16Array(hRaw.buffer);
        rangeI16 = new Int16Array(rRaw.buffer);
        recomputeGlobalHotSeries();
        setupUI();
        renderAll();
        document.getElementById("loadingOverlay").style.display = "none";
      }} catch (err) {{
        document.getElementById("loadingOverlay").innerHTML =
          `<div style="color:#f87171;">압축 해제 오류: ${{err.message}}</div>`;
        console.error(err);
      }}
    }})();
  </script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"저장 완료: {OUT_HTML} ({OUT_HTML.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
