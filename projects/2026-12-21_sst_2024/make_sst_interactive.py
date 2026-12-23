"""2024년 한반도 주변 해수면 온도(SST) 인터랙티브 HTML 탐색기 생성 스크립트.

원본 NetCDF 파일은 읽기 전용으로만 열며 수정하지 않습니다.
외부 CDN 없이 오프라인 단일 HTML 파일(sst_2024_interactive.html)로 동작합니다.

주요 기능:
  - 날짜 슬라이더 / 달력 / 이전·다음날 / 재생·일시정지 / 속도 조절 / 월별 바로가기
  - 보기 모드 전환: 일별 SST, 월평균 SST, 전일 대비 변화(ΔSST), 고수온 일수(≥28°C), 연교차
  - 색상 팔레트 전환 (RdYlBu_r, turbo, viridis) 및 ≥28°C / ≥30°C 영역 강조
  - 지도 마우스 오버 좌표·수온 툴팁, 바다 클릭 시 해당 지점 366일 시계열 즉시 비교
  - 시계열 그래프 클릭 시 해당 날짜 지도로 이동
  - 이상 수치/극값 날짜 바로가기 버튼
"""

import base64
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

# --- 설정 ---
OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-21_sst_2024"
NC_PATH = DATA_DIR / "sst.day.mean.2024.nc"
OUT_HTML = OUT_DIR / "sst_2024_interactive.html"

LAT_MIN, LAT_MAX = 28.0, 46.0
LON_MIN, LON_MAX = 118.0, 138.0
HOT_THRESHOLD = 28.0

# uint8 인코딩 범위 (0 = 결측/육지, 1..255 = ENC_MIN..ENC_MAX)
ENC_MIN = -2.0
ENC_MAX = 34.0
ENC_STEP = (ENC_MAX - ENC_MIN) / 254.0  # ~0.1417°C 해상도

# 대표 지점
STATIONS = [
    ("east", "동해", 37.5, 130.0, "#1d4ed8"),
    ("west", "서해", 36.0, 125.0, "#059669"),
    ("south", "남해", 34.0, 128.0, "#dc2626"),
]
# -----------


def nearest_index(arr: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(arr - target)))


def encode_uint8(arr: np.ndarray) -> str:
    """float32 배열을 0(NaN), 1..255(ENC_MIN..ENC_MAX) uint8로 양자화해 base64 반환."""
    out = np.zeros(arr.shape, dtype=np.uint8)
    valid = ~np.isnan(arr)
    q = np.round((arr[valid] - ENC_MIN) / ENC_STEP) + 1.0
    out[valid] = np.clip(q, 1, 255).astype(np.uint8)
    return base64.b64encode(out.tobytes()).decode("ascii")


def main() -> None:
    if not NC_PATH.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {NC_PATH}")

    with nc.Dataset(NC_PATH, mode="r") as ds:
        lat = np.asarray(ds.variables["lat"][:])
        lon = np.asarray(ds.variables["lon"][:])
        time_var = ds.variables["time"]
        dates_raw = nc.num2date(time_var[:], time_var.units)
        date_strs = [f"{d.year:04d}-{d.month:02d}-{d.day:02d}" for d in dates_raw]
        months = np.array([d.month for d in dates_raw], dtype=np.int32)

        lat_idx = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
        lon_idx = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
        lat_sub = lat[lat_idx].astype(np.float64)
        lon_sub = lon[lon_idx].astype(np.float64)

        sst_var = ds.variables["sst"]
        area_sub = np.ma.filled(sst_var[:, lat_idx, lon_idx], np.nan).astype(np.float32)

        # 전체 날짜별 영역 요약 통계 (빠른 UI 갱신용)
        daily_stats = []
        for t in range(area_sub.shape[0]):
            slice_t = area_sub[t]
            valid = ~np.isnan(slice_t)
            vals = slice_t[valid]
            daily_stats.append([
                round(float(np.mean(vals)), 2),
                round(float(np.min(vals)), 2),
                round(float(np.max(vals)), 2),
                int(np.sum(vals >= 28.0)),
                int(np.sum(vals >= 30.0)),
            ])

        # 월평균 배열 (12 x nlat x nlon)
        monthly_means = np.full((12, len(lat_sub), len(lon_sub)), np.nan, dtype=np.float32)
        for m in range(1, 13):
            with np.errstate(all="ignore"):
                monthly_means[m - 1] = np.nanmean(area_sub[months == m], axis=0)

        # 고수온 일수(≥28°C) 및 연교차 공간 분포
        ocean_mask = np.any(~np.isnan(area_sub), axis=0)
        with np.errstate(all="ignore"):
            hot_days = np.sum(area_sub >= HOT_THRESHOLD, axis=0).astype(np.int16)
            hot_days[~ocean_mask] = -1
            cell_max = np.nanmax(area_sub, axis=0)
            cell_min = np.nanmin(area_sub, axis=0)
            annual_range = (cell_max - cell_min).astype(np.float32)
            annual_range[~ocean_mask] = -1.0

        # 대표 지점 정확한 일별 시계열
        station_payload = []
        for sid, ko_name, t_lat, t_lon, color in STATIONS:
            i_lat = nearest_index(lat_sub, t_lat)
            i_lon = nearest_index(lon_sub, t_lon)
            series = [round(float(v), 2) if not np.isnan(v) else None for v in area_sub[:, i_lat, i_lon]]
            station_payload.append({
                "id": sid,
                "name": ko_name,
                "lat": round(float(lat_sub[i_lat]), 3),
                "lon": round(float(lon_sub[i_lon]), 3),
                "iLat": int(i_lat),
                "iLon": int(i_lon),
                "color": color,
                "values": series,
            })

        # 주요 극값 날짜 인덱스 계산
        max_idx = np.unravel_index(np.nanargmax(area_sub), area_sub.shape)
        min_idx = np.unravel_index(np.nanargmin(area_sub), area_sub.shape)

        east_arr = np.array(station_payload[0]["values"], dtype=np.float64)
        west_arr = np.array(station_payload[1]["values"], dtype=np.float64)
        south_arr = np.array(station_payload[2]["values"], dtype=np.float64)

        drop_day_idx = int(np.nanargmin(np.diff(east_arr))) + 1
        south_peak_idx = int(np.nanargmax(south_arr))
        west_trough_idx = int(np.nanargmin(west_arr))

        bookmarks = [
            {
                "label": f"최고 극값 ({date_strs[max_idx[0]][5:]}, {float(area_sub[max_idx]):.2f}°C)",
                "idx": int(max_idx[0]),
                "iLat": int(max_idx[1]),
                "iLon": int(max_idx[2]),
            },
            {
                "label": f"동·서해 급락 ({date_strs[drop_day_idx][5:]})",
                "idx": drop_day_idx,
                "iLat": station_payload[0]["iLat"],
                "iLon": station_payload[0]["iLon"],
            },
            {
                "label": f"남해 최고 ({date_strs[south_peak_idx][5:]}, {float(south_arr[south_peak_idx]):.2f}°C)",
                "idx": south_peak_idx,
                "iLat": station_payload[2]["iLat"],
                "iLon": station_payload[2]["iLon"],
            },
            {
                "label": f"서해 최저 ({date_strs[west_trough_idx][5:]}, {float(west_arr[west_trough_idx]):.2f}°C)",
                "idx": west_trough_idx,
                "iLat": station_payload[1]["iLat"],
                "iLon": station_payload[1]["iLon"],
            },
            {
                "label": f"최저 극값 ({date_strs[min_idx[0]][5:]}, {float(area_sub[min_idx]):.2f}°C)",
                "idx": int(min_idx[0]),
                "iLat": int(min_idx[1]),
                "iLon": int(min_idx[2]),
            },
        ]

        # Base64 인코딩
        daily_b64 = encode_uint8(area_sub)
        monthly_b64 = encode_uint8(monthly_means)
        hot_b64 = base64.b64encode(hot_days.tobytes()).decode("ascii")
        range_b64 = base64.b64encode(np.round(annual_range * 10).astype(np.int16).tobytes()).decode("ascii")

    meta = {
        "nTime": int(area_sub.shape[0]),
        "nLat": int(len(lat_sub)),
        "nLon": int(len(lon_sub)),
        "lats": [round(float(v), 3) for v in lat_sub],
        "lons": [round(float(v), 3) for v in lon_sub],
        "dates": date_strs,
        "months": [int(m) for m in months],
        "encMin": ENC_MIN,
        "encStep": ENC_STEP,
        "oceanCells": int(ocean_mask.sum()),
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
  <title>2024년 한반도 주변 SST 인터랙티브 탐색기</title>
  <style>
    :root {{
      --bg: #f1f5f9;
      --surface: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --accent: #0284c7;
      --accent-soft: #e0f2fe;
      --danger: #dc2626;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 20px 18px 42px;
      font-family: -apple-system, BlinkMacSystemFont, "Malgun Gothic", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    .container {{
      max-width: 1280px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
      margin-bottom: 14px;
      padding-bottom: 12px;
      border-bottom: 2px solid #e2e8f0;
    }}
    h1 {{
      margin: 0;
      font-size: 1.45rem;
      letter-spacing: -0.02em;
    }}
    .meta-line {{
      margin: 0;
      font-size: 0.85rem;
      color: var(--muted);
    }}
    .back-link {{
      color: var(--accent);
      text-decoration: none;
      font-size: 0.86rem;
      font-weight: 600;
    }}
    .back-link:hover {{ text-decoration: underline; }}
    .card {{
      background: var(--surface);
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 14px 16px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
      margin-bottom: 14px;
    }}
    .controls-top {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 12px;
    }}
    .btn-group {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    button, select, input[type="date"] {{
      font-family: inherit;
      font-size: 0.84rem;
      padding: 6px 10px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      cursor: pointer;
    }}
    button:hover {{ background: #f8fafc; }}
    button.active {{
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
      font-weight: 600;
    }}
    button.bookmark {{
      background: #fef2f2;
      border-color: #fecaca;
      color: #991b1b;
      font-size: 0.78rem;
      padding: 4px 8px;
    }}
    button.bookmark:hover {{ background: #fee2e2; }}
    .timeline-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    .timeline-row input[type="range"] {{
      flex: 1 1 260px;
      min-width: 180px;
      accent-color: var(--accent);
      cursor: pointer;
    }}
    .months-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      margin-top: 8px;
    }}
    .months-row button {{
      padding: 3px 8px;
      font-size: 0.78rem;
      border-radius: 5px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 10px 12px;
    }}
    .kpi-label {{
      font-size: 0.75rem;
      color: var(--muted);
    }}
    .kpi-val {{
      font-size: 1.25rem;
      font-weight: 700;
      color: var(--accent);
      margin-top: 2px;
    }}
    .kpi-sub {{
      font-size: 0.74rem;
      color: var(--muted);
    }}
    .main-grid {{
      display: grid;
      grid-template-columns: minmax(340px, 520px) 1fr;
      gap: 14px;
      align-items: start;
    }}
    @media (max-width: 960px) {{
      .main-grid {{ grid-template-columns: 1fr; }}
    }}
    .map-wrap {{
      position: relative;
      display: inline-block;
      width: 100%;
    }}
    #mapCanvas {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 8px;
      border: 1px solid #e2e8f0;
      cursor: crosshair;
      background: #d9d9d9;
    }}
    #chartCanvas {{
      width: 100%;
      height: 360px;
      display: block;
      border-radius: 8px;
      border: 1px solid #e2e8f0;
      cursor: pointer;
      background: #fff;
    }}
    .tooltip {{
      position: fixed;
      pointer-events: none;
      background: rgba(15, 23, 42, 0.92);
      color: #f8fafc;
      padding: 6px 9px;
      border-radius: 6px;
      font-size: 0.78rem;
      line-height: 1.35;
      z-index: 99;
      display: none;
      white-space: nowrap;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }}
    .legend-bar {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-top: 8px;
      font-size: 0.78rem;
      color: var(--muted);
    }}
    #cbarCanvas {{
      flex: 1;
      height: 14px;
      border-radius: 4px;
      border: 1px solid #cbd5e1;
    }}
    .series-controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 10px;
      font-size: 0.82rem;
    }}
    .checks {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }}
    .checks label {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      cursor: pointer;
      font-weight: 500;
    }}
    .swatch {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      display: inline-block;
    }}
    .picked-info {{
      margin-top: 10px;
      padding: 10px 12px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      font-size: 0.82rem;
      color: var(--text);
    }}
    .hint {{
      font-size: 0.77rem;
      color: var(--muted);
      margin-top: 6px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>2024년 한반도 주변 SST 인터랙티브 탐색기</h1>
        <p class="meta-line">원본: sst.day.mean.2024.nc (0.25° 격자, {meta['nLat']}×{meta['nLon']}, 366일) · 오프라인 단일 파일</p>
      </div>
      <div style="display: flex; gap: 12px; flex-wrap: wrap;">
        <a class="back-link" href="sst_2024_global_interactive.html">전 세계 대화면 탐색기 →</a>
        <a class="back-link" href="sst_2024_report.html">← 요약 리포트 보기</a>
      </div>
    </header>

    <section class="card">
      <div class="controls-top">
        <div class="btn-group" id="modeBtns">
          <button data-mode="daily" class="active">일별 SST</button>
          <button data-mode="monthly">월평균 SST</button>
          <button data-mode="diff">전일 대비 ΔSST</button>
          <button data-mode="hot">고수온 일수 (≥28°C)</button>
          <button data-mode="range">연교차 (최고−최저)</button>
        </div>
        <div class="btn-group">
          <select id="cmapSel" title="색상 팔레트">
            <option value="RdYlBu_r">팔레트: RdYlBu_r</option>
            <option value="turbo">팔레트: turbo</option>
            <option value="viridis">팔레트: viridis</option>
          </select>
          <label style="display:inline-flex; align-items:center; gap:6px; font-size:0.82rem; padding:4px 8px; border:1px solid var(--border); border-radius:7px; background:#fff;">
            <input type="checkbox" id="hlEnable" />
            <span>기준 온도 강조</span>
            <input type="range" id="hlSlider" min="5" max="32" step="0.5" value="28" style="width:90px; accent-color:#dc2626;" />
            <strong id="hlVal" style="min-width:44px; text-align:right; color:#dc2626;">28.0°C</strong>
          </label>
        </div>
      </div>

      <div class="timeline-row">
        <button id="playBtn">▶ 재생</button>
        <button id="prevBtn" title="이전 날">◀</button>
        <input id="daySlider" type="range" min="0" max="365" value="227" />
        <button id="nextBtn" title="다음 날">▶</button>
        <input id="datePicker" type="date" min="2024-01-01" max="2024-12-31" value="2024-08-15" />
        <select id="speedSel" title="재생 속도">
          <option value="120">느림</option>
          <option value="60" selected>보통</option>
          <option value="25">빠름</option>
        </select>
      </div>

      <div class="months-row" id="monthsRow"></div>
      <div class="btn-group" id="bookmarkRow" style="margin-top:8px;"></div>
    </section>

    <section class="kpi-grid" id="kpiGrid"></section>

    <section class="main-grid">
      <div class="card" style="margin-bottom:0;">
        <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:8px;">
          <strong id="mapTitle" style="font-size:0.96rem;">2024-08-15 일별 SST</strong>
          <span id="mapSub" style="font-size:0.78rem; color:var(--muted);">바다 클릭 시 시계열 추가</span>
        </div>
        <div class="map-wrap">
          <canvas id="mapCanvas" width="560" height="520"></canvas>
        </div>
        <div class="legend-bar">
          <span id="cbarMin">0°C</span>
          <canvas id="cbarCanvas" width="240" height="14"></canvas>
          <span id="cbarMax">32°C</span>
        </div>
        <div class="hint">※ 지도에 마우스를 올리면 좌표·수치를 볼 수 있고, 바다 격자를 클릭하면 오른쪽 시계열 그래프에 해당 지점이 추가됩니다.</div>
      </div>

      <div class="card" style="margin-bottom:0;">
        <div class="series-controls">
          <div class="checks">
            <label><input type="checkbox" id="chkEast" checked /> <span class="swatch" style="background:#1d4ed8;"></span>동해</label>
            <label><input type="checkbox" id="chkWest" checked /> <span class="swatch" style="background:#059669;"></span>서해</label>
            <label><input type="checkbox" id="chkSouth" checked /> <span class="swatch" style="background:#dc2626;"></span>남해</label>
            <label><input type="checkbox" id="chkPicked" checked /> <span class="swatch" style="background:#7c3aed;"></span>선택 지점</label>
          </div>
          <div class="btn-group" id="chartModeBtns">
            <button data-cmode="sst" class="active">일별 SST</button>
            <button data-cmode="diff">일일 변동폭 ΔSST</button>
          </div>
        </div>
        <canvas id="chartCanvas" width="680" height="360"></canvas>
        <div class="picked-info" id="pickedInfo">
          선택 지점: 아직 없음 (왼쪽 지도에서 바다를 클릭해 보세요!)
        </div>
        <div class="hint">※ 시계열 그래프의 아무 날짜나 클릭하면 왼쪽 지도가 그 날짜로 바로 이동합니다.</div>
      </div>
    </section>
  </div>

  <div class="tooltip" id="tooltip"></div>

  <script>
    const META = {meta_json};
    const DAILY_B64 = "{daily_b64}";
    const MONTHLY_B64 = "{monthly_b64}";
    const HOT_B64 = "{hot_b64}";
    const RANGE_B64 = "{range_b64}";

    function b64ToBytes(b64) {{
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return bytes;
    }}

    const dailyU8 = b64ToBytes(DAILY_B64);
    const monthlyU8 = b64ToBytes(MONTHLY_B64);
    const hotBytes = b64ToBytes(HOT_B64);
    const hotI16 = new Int16Array(hotBytes.buffer);
    const rangeBytes = b64ToBytes(RANGE_B64);
    const rangeI16 = new Int16Array(rangeBytes.buffer);

    const N_TIME = META.nTime, N_LAT = META.nLat, N_LON = META.nLon;
    const FRAME_SIZE = N_LAT * N_LON;

    function decodeVal(u8) {{
      return u8 === 0 ? NaN : META.encMin + (u8 - 1) * META.encStep;
    }}

    // 색상 팔레트 LUT (256단계 RGB)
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
        [0.0, 29, 78, 216], [0.3, 147, 197, 253], [0.5, 248, 250, 252],
        [0.7, 252, 165, 165], [1.0, 185, 28, 28]
      ],
      hot: [
        [0.0, 255, 255, 204], [0.3, 254, 217, 118], [0.55, 253, 141, 60],
        [0.8, 227, 26, 28], [1.0, 128, 0, 38]
      ],
      range: [
        [0.0, 252, 253, 191], [0.3, 254, 176, 120], [0.6, 183, 55, 121],
        [0.85, 81, 18, 124], [1.0, 0, 0, 4]
      ]
    }};

    // 상태
    let state = {{
      mode: "daily",      // daily | monthly | diff | hot | range
      chartMode: "sst",   // sst | diff
      dayIdx: 227,        // 2024-08-15
      cmap: "RdYlBu_r",
      hlEnabled: false,
      hlThreshold: 28.0,
      playing: false,
      timer: null,
      picked: null,       // {{iLat, iLon, series}}
    }};

    const mapCanvas = document.getElementById("mapCanvas");
    const mctx = mapCanvas.getContext("2d");
    const chartCanvas = document.getElementById("chartCanvas");
    const cctx = chartCanvas.getContext("2d");
    const cbarCanvas = document.getElementById("cbarCanvas");
    const bctx = cbarCanvas.getContext("2d");
    const tooltip = document.getElementById("tooltip");

    const MAP_PAD = {{ l: 42, r: 12, t: 12, b: 28 }};
    const CHART_PAD = {{ l: 46, r: 14, t: 18, b: 30 }};

    function getMapPlotBox() {{
      return {{
        x: MAP_PAD.l,
        y: MAP_PAD.t,
        w: mapCanvas.width - MAP_PAD.l - MAP_PAD.r,
        h: mapCanvas.height - MAP_PAD.t - MAP_PAD.b,
      }};
    }}

    function getChartPlotBox() {{
      return {{
        x: CHART_PAD.l,
        y: CHART_PAD.t,
        w: chartCanvas.width - CHART_PAD.l - CHART_PAD.r,
        h: chartCanvas.height - CHART_PAD.t - CHART_PAD.b,
      }};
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
        const cur = decodeVal(dailyU8[state.dayIdx * FRAME_SIZE + pos]);
        const prev = decodeVal(dailyU8[(state.dayIdx - 1) * FRAME_SIZE + pos]);
        return (isNaN(cur) || isNaN(prev)) ? NaN : (cur - prev);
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
      if (state.mode === "hot") return {{ vmin: 0, vmax: META.hotMax, pal: PALETTES.hot, unit: "일" }};
      if (state.mode === "range") return {{ vmin: 8, vmax: META.rangeMax, pal: PALETTES.range, unit: "°C" }};
      return {{ vmin: 0, vmax: 32, pal: PALETTES[state.cmap], unit: "°C" }};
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

    function renderMap() {{
      const box = getMapPlotBox();
      const {{ vmin, vmax, pal }} = getModeScale();
      const hl = state.hlEnabled ? state.hlThreshold : null;

      mctx.clearRect(0, 0, mapCanvas.width, mapCanvas.height);
      mctx.fillStyle = "#ffffff";
      mctx.fillRect(0, 0, mapCanvas.width, mapCanvas.height);

      // 오프스크린 이미지로 빠르게 그리기 (위도가 위쪽이 북쪽이므로 행 뒤집기)
      const off = document.createElement("canvas");
      off.width = N_LON; off.height = N_LAT;
      const octx = off.getContext("2d");
      const img = octx.createImageData(N_LON, N_LAT);

      for (let iLat = 0; iLat < N_LAT; iLat++) {{
        const py = N_LAT - 1 - iLat;
        for (let iLon = 0; iLon < N_LON; iLon++) {{
          const v = getCellValue(iLat, iLon);
          const idx = (py * N_LON + iLon) * 4;
          if (isNaN(v)) {{
            img.data[idx] = 217; img.data[idx + 1] = 217; img.data[idx + 2] = 217; img.data[idx + 3] = 255;
          }} else {{
            let t = (v - vmin) / (vmax - vmin);
            let rgb = lerpColor(pal, t);
            if (hl !== null && (state.mode === "daily" || state.mode === "monthly")) {{
              if (v >= hl) {{
                // 강조 영역은 밝은 마젠타/검정 윤곽 느낌으로 부각
                rgb = [Math.min(255, rgb[0] + 25), Math.max(0, rgb[1] - 45), Math.min(255, rgb[2] + 90)];
              }} else {{
                // 비강조 영역은 살짝 톤 다운
                rgb = [
                  Math.round(rgb[0] * 0.55 + 115),
                  Math.round(rgb[1] * 0.55 + 115),
                  Math.round(rgb[2] * 0.55 + 115),
                ];
              }}
            }}
            img.data[idx] = rgb[0]; img.data[idx + 1] = rgb[1]; img.data[idx + 2] = rgb[2]; img.data[idx + 3] = 255;
          }}
        }}
      }}
      octx.putImageData(img, 0, 0);

      mctx.imageSmoothingEnabled = false;
      mctx.drawImage(off, box.x, box.y, box.w, box.h);

      // 격자선 및 축 라벨
      mctx.strokeStyle = "rgba(15,23,42,0.22)";
      mctx.lineWidth = 0.6;
      mctx.font = "11px sans-serif";
      mctx.fillStyle = "#334155";
      mctx.textAlign = "center";
      for (let lon = 120; lon <= 138; lon += 4) {{
        const fx = (lon - META.lons[0]) / (META.lons[N_LON - 1] - META.lons[0]);
        const x = box.x + fx * box.w;
        mctx.beginPath(); mctx.moveTo(x, box.y); mctx.lineTo(x, box.y + box.h); mctx.stroke();
        mctx.fillText(`${{lon}}°E`, x, box.y + box.h + 16);
      }}
      mctx.textAlign = "right";
      for (let lat = 30; lat <= 46; lat += 4) {{
        const fy = (lat - META.lats[0]) / (META.lats[N_LAT - 1] - META.lats[0]);
        const y = box.y + box.h - fy * box.h;
        mctx.beginPath(); mctx.moveTo(box.x, y); mctx.lineTo(box.x + box.w, y); mctx.stroke();
        mctx.fillText(`${{lat}}°N`, box.x - 5, y + 4);
      }}

      mctx.strokeStyle = "#334155";
      mctx.lineWidth = 1;
      mctx.strokeRect(box.x, box.y, box.w, box.h);

      // 대표 지점 마커
      for (const st of META.stations) {{
        const x = box.x + ((st.iLon + 0.5) / N_LON) * box.w;
        const y = box.y + ((N_LAT - 1 - st.iLat + 0.5) / N_LAT) * box.h;
        mctx.beginPath(); mctx.arc(x, y, 5, 0, Math.PI * 2);
        mctx.fillStyle = st.color; mctx.fill();
        mctx.lineWidth = 1.5; mctx.strokeStyle = "#fff"; mctx.stroke();
      }}

      // 사용자가 클릭한 지점 마커
      if (state.picked) {{
        const x = box.x + ((state.picked.iLon + 0.5) / N_LON) * box.w;
        const y = box.y + ((N_LAT - 1 - state.picked.iLat + 0.5) / N_LAT) * box.h;
        mctx.beginPath(); mctx.arc(x, y, 6.5, 0, Math.PI * 2);
        mctx.fillStyle = "#7c3aed"; mctx.fill();
        mctx.lineWidth = 2; mctx.strokeStyle = "#fff"; mctx.stroke();
      }}

      // 제목 업데이트
      const dStr = META.dates[state.dayIdx];
      const mNum = META.months[state.dayIdx];
      const titles = {{
        daily: `${{dStr}} 일별 SST`,
        monthly: `2024년 ${{mNum}}월 월평균 SST`,
        diff: state.dayIdx === 0 ? `${{dStr}} (전일 데이터 없음)` : `${{META.dates[state.dayIdx - 1]}} → ${{dStr}} 전일 대비 ΔSST`,
        hot: `2024년 고수온 일수 (SST ≥ 28°C)`,
        range: `2024년 연교차 (일별 최고 − 최저)`,
      }};
      document.getElementById("mapTitle").textContent = titles[state.mode];
      renderColorbar();
    }}

    function renderKPIs() {{
      const dIdx = state.dayIdx;
      const dStr = META.dates[dIdx];
      const [mean, mn, mx, hot28, hot30] = META.dailyStats[dIdx];
      // 현재 기준 온도 슬라이더 이상의 바다 격자 수 및 비율(%) 계산
      let hlCount = 0;
      const offset = dIdx * FRAME_SIZE;
      for (let i = 0; i < FRAME_SIZE; i++) {{
        const v = decodeVal(dailyU8[offset + i]);
        if (!isNaN(v) && v >= state.hlThreshold) hlCount++;
      }}
      const hlPct = ((hlCount / META.oceanCells) * 100).toFixed(1);
      const hot28Pct = ((hot28 / META.oceanCells) * 100).toFixed(1);
      const stCards = META.stations.map(st => {{
        const v = st.values[dIdx];
        const prev = dIdx > 0 ? st.values[dIdx - 1] : null;
        const diff = (v !== null && prev !== null) ? (v - prev) : null;
        const dTxt = diff === null ? "-" : `${{diff >= 0 ? "+" : ""}}${{diff.toFixed(2)}}°C`;
        return `<div class="kpi">
          <div class="kpi-label">${{st.name}} (${{st.lat.toFixed(2)}}°N, ${{st.lon.toFixed(2)}}°E)</div>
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
          <div class="kpi-label">영역 일평균</div>
          <div class="kpi-val">${{mean.toFixed(2)}}°C</div>
          <div class="kpi-sub">최저 ${{mn.toFixed(1)}} / 최고 ${{mx.toFixed(1)}}°C</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">당일 ≥${{state.hlThreshold.toFixed(1)}}°C (바다 대비)</div>
          <div class="kpi-val">${{hlPct}}%</div>
          <div class="kpi-sub">${{hlCount}} / ${{META.oceanCells}}격자 (≥28°C: ${{hot28Pct}}%)</div>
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
        el.textContent = "선택 지점: 아직 없음 (왼쪽 지도에서 바다를 클릭해 보세요!)";
        return;
      }}
      const {{ iLat, iLon, series }} = state.picked;
      const lat = META.lats[iLat], lon = META.lons[iLon];
      const valid = series.filter(v => v !== null);
      const mean = valid.reduce((a, b) => a + b, 0) / valid.length;
      const mn = Math.min(...valid), mx = Math.max(...valid);
      const mnIdx = series.indexOf(mn), mxIdx = series.indexOf(mx);
      const hot28 = valid.filter(v => v >= 28).length;
      const hot30 = valid.filter(v => v >= 30).length;
      const cur = series[state.dayIdx];
      el.innerHTML = `
        <strong>선택 지점 (${{lat.toFixed(3)}}°N, ${{lon.toFixed(3)}}°E)</strong> ·
        선택일 수온: <strong>${{cur !== null ? cur.toFixed(2) + "°C" : "-"}}</strong> ·
        연평균: <strong>${{mean.toFixed(2)}}°C</strong> ·
        최저: <strong>${{mn.toFixed(2)}}°C</strong> (${{META.dates[mnIdx].slice(5)}}) ·
        최고: <strong>${{mx.toFixed(2)}}°C</strong> (${{META.dates[mxIdx].slice(5)}}) ·
        ≥28°C: <strong>${{hot28}}일</strong> · ≥30°C: <strong>${{hot30}}일</strong> ·
        연교차: <strong>${{(mx - mn).toFixed(2)}}°C</strong>
      `;
    }}

    function renderChart() {{
      const box = getChartPlotBox();
      cctx.clearRect(0, 0, chartCanvas.width, chartCanvas.height);
      cctx.fillStyle = "#ffffff";
      cctx.fillRect(0, 0, chartCanvas.width, chartCanvas.height);

      const show = {{
        east: document.getElementById("chkEast").checked,
        west: document.getElementById("chkWest").checked,
        south: document.getElementById("chkSouth").checked,
        picked: document.getElementById("chkPicked").checked && state.picked !== null,
      }};

      const lines = [];
      for (const st of META.stations) {{
        if (show[st.id]) lines.push({{ name: st.name, color: st.color, vals: st.values }});
      }}
      if (show.picked) {{
        lines.push({{ name: "선택 지점", color: "#7c3aed", vals: state.picked.series }});
      }}

      const isDiff = state.chartMode === "diff";
      const seriesToDraw = lines.map(line => {{
        if (!isDiff) return line;
        const d = [null];
        for (let t = 1; t < N_TIME; t++) {{
          const a = line.vals[t], b = line.vals[t - 1];
          d.push((a === null || b === null) ? null : (a - b));
        }}
        return {{ ...line, vals: d }};
      }});

      const vmin = isDiff ? -2.3 : 0;
      const vmax = isDiff ? 1.4 : 33;

      const xAt = t => box.x + (t / (N_TIME - 1)) * box.w;
      const yAt = v => box.y + box.h - ((v - vmin) / (vmax - vmin)) * box.h;

      // 격자선
      cctx.strokeStyle = "#e2e8f0";
      cctx.lineWidth = 0.8;
      cctx.font = "11px sans-serif";
      cctx.fillStyle = "#475569";
      cctx.textAlign = "right";
      const yStep = isDiff ? 0.5 : 5;
      for (let yv = Math.ceil(vmin / yStep) * yStep; yv <= vmax; yv += yStep) {{
        const y = yAt(yv);
        cctx.beginPath(); cctx.moveTo(box.x, y); cctx.lineTo(box.x + box.w, y); cctx.stroke();
        cctx.fillText(isDiff ? yv.toFixed(1) : `${{yv}}°`, box.x - 6, y + 4);
      }}

      // 기준선 (SST 기준 온도 슬라이더 or ΔSST 0°C)
      const refY = isDiff ? yAt(0) : yAt(state.hlThreshold);
      cctx.save();
      cctx.setLineDash([4, 4]);
      cctx.strokeStyle = isDiff ? "#64748b" : "#f97316";
      cctx.lineWidth = 1;
      cctx.beginPath(); cctx.moveTo(box.x, refY); cctx.lineTo(box.x + box.w, refY); cctx.stroke();
      cctx.restore();

      // 월 눈금
      cctx.textAlign = "center";
      for (let m = 1; m <= 12; m++) {{
        const idx = META.months.indexOf(m);
        if (idx >= 0) {{
          const x = xAt(idx);
          cctx.beginPath(); cctx.moveTo(x, box.y); cctx.lineTo(x, box.y + box.h);
          cctx.strokeStyle = "#f1f5f9"; cctx.stroke();
          cctx.fillStyle = "#475569";
          cctx.fillText(`${{m}}월`, x + 14, box.y + box.h + 18);
        }}
      }}

      // 선택 날짜 수직선
      const selX = xAt(state.dayIdx);
      cctx.strokeStyle = "rgba(15,23,42,0.45)";
      cctx.lineWidth = 1.2;
      cctx.beginPath(); cctx.moveTo(selX, box.y); cctx.lineTo(selX, box.y + box.h); cctx.stroke();

      // 시계열 선 그리기
      for (const s of seriesToDraw) {{
        cctx.strokeStyle = s.color;
        cctx.lineWidth = s.name === "선택 지점" ? 2.1 : 1.5;
        cctx.beginPath();
        let started = false;
        for (let t = 0; t < N_TIME; t++) {{
          const v = s.vals[t];
          if (v === null || isNaN(v)) {{ started = false; continue; }}
          const x = xAt(t), y = yAt(v);
          if (!started) {{ cctx.moveTo(x, y); started = true; }}
          else cctx.lineTo(x, y);
        }}
        cctx.stroke();

        // 현재 날짜 점
        const cv = s.vals[state.dayIdx];
        if (cv !== null && !isNaN(cv)) {{
          cctx.beginPath(); cctx.arc(selX, yAt(cv), 4.2, 0, Math.PI * 2);
          cctx.fillStyle = s.color; cctx.fill();
          cctx.strokeStyle = "#fff"; cctx.lineWidth = 1.2; cctx.stroke();
        }}
      }}

      cctx.strokeStyle = "#94a3b8";
      cctx.lineWidth = 1;
      cctx.strokeRect(box.x, box.y, box.w, box.h);
    }}

    function syncControls() {{
      document.getElementById("daySlider").value = state.dayIdx;
      document.getElementById("datePicker").value = META.dates[state.dayIdx];
      const curM = META.months[state.dayIdx];
      document.querySelectorAll("#monthsRow button").forEach(b => {{
        b.classList.toggle("active", Number(b.dataset.m) === curM);
      }});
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

    // 월 버튼 생성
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

    // 이상 수치 바로가기 버튼 생성
    const bookmarkRow = document.getElementById("bookmarkRow");
    for (const bm of META.bookmarks) {{
      const btn = document.createElement("button");
      btn.className = "bookmark";
      btn.textContent = "★ " + bm.label;
      btn.addEventListener("click", () => {{
        state.picked = {{ iLat: bm.iLat, iLon: bm.iLon, series: computePickedSeries(bm.iLat, bm.iLon) }};
        state.dayIdx = bm.idx;
        if (bm.label.includes("급락")) state.mode = "diff";
        else if (state.mode !== "daily" && state.mode !== "monthly") state.mode = "daily";
        document.querySelectorAll("#modeBtns button").forEach(b => b.classList.toggle("active", b.dataset.mode === state.mode));
        renderAll();
      }});
      bookmarkRow.appendChild(btn);
    }}

    // 이벤트 연결
    document.querySelectorAll("#modeBtns button").forEach(btn => {{
      btn.addEventListener("click", () => {{
        state.mode = btn.dataset.mode;
        document.querySelectorAll("#modeBtns button").forEach(b => b.classList.toggle("active", b === btn));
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

    document.getElementById("cmapSel").addEventListener("change", e => {{
      state.cmap = e.target.value;
      renderMap();
    }});
    document.getElementById("hlEnable").addEventListener("change", e => {{
      state.hlEnabled = e.target.checked;
      renderMap();
    }});
    document.getElementById("hlSlider").addEventListener("input", e => {{
      state.hlThreshold = Number(e.target.value);
      document.getElementById("hlVal").textContent = `${{state.hlThreshold.toFixed(1)}}°C`;
      if (!state.hlEnabled) {{
        state.hlEnabled = true;
        document.getElementById("hlEnable").checked = true;
      }}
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
    document.getElementById("speedSel").addEventListener("change", () => {{
      if (state.playing) {{ togglePlay(); togglePlay(); }}
    }});
    ["chkEast", "chkWest", "chkSouth", "chkPicked"].forEach(id => {{
      document.getElementById(id).addEventListener("change", renderChart);
    }});

    // 지도 마우스 오버/클릭
    function mapEventToCell(e) {{
      const rect = mapCanvas.getBoundingClientRect();
      const cx = (e.clientX - rect.left) * (mapCanvas.width / rect.width);
      const cy = (e.clientY - rect.top) * (mapCanvas.height / rect.height);
      const box = getMapPlotBox();
      if (cx < box.x || cx > box.x + box.w || cy < box.y || cy > box.y + box.h) return null;
      const iLon = Math.min(N_LON - 1, Math.max(0, Math.floor(((cx - box.x) / box.w) * N_LON)));
      const iLat = Math.min(N_LAT - 1, Math.max(0, N_LAT - 1 - Math.floor(((cy - box.y) / box.h) * N_LAT)));
      return {{ iLat, iLon }};
    }}

    mapCanvas.addEventListener("mousemove", e => {{
      const cell = mapEventToCell(e);
      if (!cell) {{ tooltip.style.display = "none"; return; }}
      const v = getCellValue(cell.iLat, cell.iLon);
      const lat = META.lats[cell.iLat], lon = META.lons[cell.iLon];
      const unit = state.mode === "hot" ? "일" : (state.mode === "diff" ? "°C/일" : "°C");
      const valTxt = isNaN(v) ? "육지(결측)" : (state.mode === "hot" ? `${{v}}${{unit}}` : (state.mode === "diff" && v >= 0 ? `+${{v.toFixed(2)}}${{unit}}` : `${{v.toFixed(2)}}${{unit}}`));
      tooltip.style.display = "block";
      tooltip.style.left = `${{e.clientX + 12}}px`;
      tooltip.style.top = `${{e.clientY + 12}}px`;
      tooltip.innerHTML = `${{lat.toFixed(3)}}°N, ${{lon.toFixed(3)}}°E<br/><strong>${{valTxt}}</strong>`;
    }});
    mapCanvas.addEventListener("mouseleave", () => {{ tooltip.style.display = "none"; }});
    mapCanvas.addEventListener("click", e => {{
      const cell = mapEventToCell(e);
      if (!cell) return;
      const series = computePickedSeries(cell.iLat, cell.iLon);
      if (series.every(v => v === null)) {{
        const lat = META.lats[cell.iLat], lon = META.lons[cell.iLon];
        document.getElementById("pickedInfo").innerHTML =
          `<strong>육지(자료 없음)</strong> — (${{lat.toFixed(3)}}°N, ${{lon.toFixed(3)}}°E)는 육지 격자여서 수온 시계열이 없습니다.`;
        return;
      }}
      state.picked = {{ iLat: cell.iLat, iLon: cell.iLon, series }};
      document.getElementById("chkPicked").checked = true;
      renderAll();
    }});

    // 시계열 그래프 클릭 → 해당 날짜로 이동
    chartCanvas.addEventListener("click", e => {{
      const rect = chartCanvas.getBoundingClientRect();
      const cx = (e.clientX - rect.left) * (chartCanvas.width / rect.width);
      const box = getChartPlotBox();
      if (cx < box.x || cx > box.x + box.w) return;
      const idx = Math.round(((cx - box.x) / box.w) * (N_TIME - 1));
      setDay(idx);
    }});

    renderAll();
  </script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    size_mb = OUT_HTML.stat().st_size / (1024 * 1024)
    print(f"저장 완료: {OUT_HTML} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
