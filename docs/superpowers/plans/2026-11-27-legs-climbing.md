# Robot có chân trong huấn luyện leo: kế hoạch thực hiện

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** đưa robot thật có chân (`ROBOT=real`, sinh từ `cad/src/real`) vào toàn bộ đường huấn luyện leo (C task, MJX, tham chiếu, chương trình học, đánh giá) sao cho chính sách điều khiển cả 12 khớp chân và tự học dùng chân **trong không khí** để lắc tạo đà và dời trọng tâm; chân chạm tường hay thanh là kết thúc tập.

**Architecture:** một công tắc `ROBOT` (đã có trong `cad/src/lib/spec.py`) chọn mô hình cho cả `rl/`; mọi kích thước (số khớp, cảm biến, giới hạn mô-men) đọc từ mô hình chứ không gõ tay; mặc định vẫn là v2. Chân không có va chạm vật lý với tường/thanh: một phép đo khoảng cách hình học (cùng code numpy/jax cho C và MJX, như `rl/lidar.py`) phát hiện chân chạm và kết thúc tập như rơi. Mọi việc làm trên nhánh `legs-full-robot`; `main` không bị đụng.

**Tech Stack:** MuJoCo 3 + MJX (JAX, Warp), build123d/cadgen, SB3 PPO, numpy.

**Spec:** chưa có spec riêng; phần "Kết quả kiểm tra" dưới đây là spec. Liên quan: `docs/superpowers/specs/2026-11-25-full-robot-locked-spec.md` (robot thật đã chốt), `docs/superpowers/specs/2026-11-24-legs-design.md` (bản cũ: chân thả lỏng, không dùng trong RL — bản này thay thế điểm đó).

---

## Kết quả kiểm tra (2026-11-27, nhánh `legs-full-robot`, commit 25aaf08)

### A. Có HAI robot "có chân", và không cái nào khớp cả hai yêu cầu

| | `urdf/full` (ROBOT=full, mô hình sim) | robot thật đã chốt (`cad/src/real`) |
|---|---|---|
| khối lượng | 63.848 kg (đo trên `scene.xml`) | 98.3 kg vẽ, ~101.8 kg đủ dây, ốc |
| actuator | RS04 / X12-320 / AK80-64 / AKE90-8 / AK60-39 | ENCOS A13720 / A10020 / A8112, X15-450 khuỷu, AKE90-8, AK60-39 |
| thứ tự hông | pitch → roll → yaw (G1) | yaw → roll → pitch (KAIST/H1), ba trục cắt nhau |
| tâm hông cách nhau | 146 mm | 200 mm |
| đùi / cẳng | 0.32 / 0.32 m | 0.34 / 0.34 m |
| trục dạng vai | như v2 | y = ±225 mm |
| lidar | 4 Mid-360 + lồng | 3 RoboSense Airy, không lồng |
| truyền động | khớp thẳng (cổ chân quy đổi) | 4 khâu ở gối, thanh-tay quay ở hông roll và cổ chân |

Spec đã chốt tự ghi: "re-measure [arm needs] on a model built from this CAD before buying actuators". Chưa có URDF/scene nào sinh từ `cad/src/real`. Huấn luyện trên `urdf/full` là huấn luyện cho một robot sẽ không được chế tạo.

### B. `urdf/full` đang lệch chính nó

1. `spec.py` (ROBOT=full) đặt `HIP_KEY = "X12-320"`, nhưng `urdf/full/scene.xml` dòng 832 vẫn là RS04 120 N.m; `_actuators.json` thiếu `picks` cho hông.
2. `spec.STOW` = hip pitch +30°, nhưng keyframe `hang_on_rung` của `urdf/full/scene.xml` để chân ở 0 (qpos[24] = 0.018, ctrl chân = 0).
3. `urdf/README.md` mục "The full robot (legs)" ghi 69.19 kg, X15 khuỷu trên nhánh 72 V, boost converter — là bản đầu đã bị thay. `README.md` ghi 63.8 kg, RS04 + belt gối. Ba nguồn, ba con số.

### C. `rl/` gắn cứng vào v2 (17 khớp) — vỡ ngay khi đổi robot

| chỗ | vấn đề |
|---|---|
| `rl/__init__.py:17` | `SCENE` luôn là `urdf/scene.xml` |
| `rl/estimator.py:15` `JOINTS` | danh sách 17 khớp gõ tay; mọi nơi index theo nó |
| `rl/climb_task.py:70` `SEN_SHAPE` | q/dq/tau = (17,) |
| `rl/climb_task.py` main/self-test (≈20 chỗ) | `np.zeros(17)`, `rng.uniform(..., 17)` |
| `rl/mjx_task.py:153,1145` | ctrl (17,), `np.zeros((n, 17))` |
| `rl/mjx_scene.py:627` | `assert ... m.nu == full.nu == 17` |
| `rl/mjx_scene.py` `_arm`, stand-in | chỉ thân/tay/móc có capsule thay thế; chân sẽ **không có va chạm** trong MJX → chân xuyên tường |
| `rl/train_ppo.py:208`, `rl/eval.py:109,193,339` | action space (17,) |
| `rl/eval.py:44` `RATED` | tra theo mô-men đỉnh 120/72/24 → KeyError với 320/170/180/400... |
| `rl/plan.py:417` `mirror_joints` | `neg` có `'waist_yaw'` nhưng không có `yaw` của hông → lật trái/phải sai hip yaw |
| `rl/lidar.py:39` `NAMES` | 4 Mid-360 cố định, FOV Mid-360 |
| `rl/walls.py:33` `HY = 0.157`, `rl/climb_task.py:310` `HOP_UP = 0.65` | đo trên v2 (vị trí móc lúc treo, tầm với 0.56) |
| `urdf/climbing_env.py:8-15` | GRIP_BAND, THROAT, CAPTURE đo trên móc + ngón AK45-36 của v2 |
| `rl/fixtures/*.npz`, `rsi.npz` | 19 cú leo, 7372 trạng thái, qpos 24 chiều của v2; chân của v2-climbs đâm 157-165 mm vào tường (`urdf/README.md`) |
| 8 cú leo "taught" | ghi lại từ policy cũ của v2 — không thể ghi lại cho robot mới |
| `rl/train_ppo.py:169` `robot_stamp` | băm `urdf/scene.xml` → không biết robot nào |

Thứ tự qpos/actuator của `urdf/full`: 17 khớp v2 trước, 12 khớp chân nối sau (đã kiểm). Nối thêm vào cuối nên mọi index tay giữ nguyên.

### D. Logic phần thưởng/quan sát khi có chân

| thành phần | ảnh hưởng | kết luận |
|---|---|---|
| `K_FLIGHT`, timer `released` (`_attached`) | chỉ hỏi tải trên móc | **giữ nguyên**; chân không được chạm nên không thể đỡ thân (D2) |
| chân chạm tường/thanh | hiện không có luật nào; trong MJX chân không có va chạm | **mới**: kết thúc tập, `FAIL_R` (Task 4) |
| route potential, K_BANK/K_REACH | theo họng móc | lắc chân tạo đà (vd. họ 3, leo lên) tự được trả qua tiến độ của tay; không cần số hạng mới |
| `K_EFFORT` (N.m trên mức treo yên), `K_FIGHT` (N) | tuyệt đối theo N.m/N; robot nặng ~4x → phạt tăng ~4x so với SUCCESS_R=10 | phải chạy lại incentive test (`python -m rl.climb_task`); có thể chia theo `tau_idle`/`weight` |
| `_internal` | chỉ hai cổ tay | chân đẩy tường không bị tính là "tự đánh nhau": chấp nhận |
| quan sát 145 số | +12 × (q, dq, tau, ctrl) = 193 | tự động khi SEN_SHAPE đọc từ mô hình; không thêm cảm biến (luật phần cứng): tiếp xúc bàn chân đọc gián tiếp qua mô-men khớp chân |
| `tau_idle` | đọc từ lần reset (tư thế treo) | đúng, miễn keyframe đặt chân ở STOW |
| DR (mass, friction, torque, lag) | theo nbody/nu | tự động |
| tham chiếu (rsi, clone) | qpos/ctrl 24/17 chiều | phải tìm lại toàn bộ (Phase 6) |
| lidar | chân che tầm nhìn xuống | tự động qua site `occ_*` nếu scene sinh đủ |
| hiệu năng MJX | +12 thân, không thêm cặp va chạm (D2), thêm một phép đo khoảng cách mỗi substep; băng thông là nút cổ chai (`mjx-throughput-bandwidth`) | đo lại fps, ENVS |

---

## Quyết định (chủ dự án đã duyệt, 2026-11-27)

- **D1 — robot để train:** sinh mô hình sim từ CAD robot thật, `ROBOT=real` → `urdf/real/`, kèm lidar 3 Airy (**D4** đi theo D1). `urdf/full` chỉ được dọn cho đúng (Task 1b), không train.
- **D2 — chân chỉ lắc trong không khí:** tạo đà và dời trọng tâm; chân (đùi, cẳng, bàn chân, khâu hông) chạm tường hay thanh nào = kết thúc tập với `FAIL_R`, như rơi. Không có va chạm vật lý chân↔tường/thanh, không thêm số hạng thưởng cho chân.
- **D3 — v2 ở `main`:** `main` giữ v2 mặc định và không bị ảnh hưởng gì. Mọi thay đổi của plan này nằm trên nhánh `legs-full-robot`; không merge, không rebase vào `main`, không đổi tag `paper-v1`. Trên nhánh, `ROBOT` vẫn mặc định `v2` để các phép thử v2 còn chạy được làm mốc so sánh.
- **D5 — tham chiếu:** CEM tìm 19 cú leo với chân giữ ở `STOW`; RL tự học dùng chân. Chỉ mở khớp chân cho cú nào STOW không qua.

## Global Constraints

- Phạm vi huấn luyện và đánh giá là **7 bài / họ 1-7** như hiện hành (`rl/paper_run.sh` FAMILIES=1-7, `rl.paper_eval` họ 1-7, `rsi.DROPPED` bỏ cú leo bài 8-9). Bài/họ 8-9 vẫn có trong `LESSONS`/`walls.FAMILIES` (việc đang dở) nên các self-test vẫn duyệt chúng, nhưng không lấy chúng làm tiêu chí hay mục tiêu.
- Chỉ làm và commit trên nhánh `legs-full-robot`; không đụng `main`, không push lên `main`, không di chuyển tag `paper-v1`.
- CPU máy Mac ≤ 60 %: một tiến trình nặng mỗi lúc, `taskpolicy -b .venv/bin/python`, bỏ nếu > 700 % trong 30 s đầu; probe nhỏ (REP 6-12). Huấn luyện/CEM lớn chạy trên box GPU thuê.
- Quan sát chỉ đọc cảm biến hợp lệ phần cứng (encoder, IMU thô, F/T hai tay, pad, lidar-map, SLAM); không thêm cảm biến nào. Ground truth chỉ trong thưởng/thành công/test.
- `ROBOT=v2` (mặc định) phải ra đúng như hiện tại: `rl.mjx_check task/physics/warp/dr` và `train_ppo --self-check` pass, `robot_stamp()` của v2 không đổi.
- MJX: thứ gì chạm thanh phải là capsule/sphere, không bao giờ box (`mjx-capsule-box-bug`); hai capsule song song cho 1 contact trong MJX vs 2 trong C (`mjx-parallel-capsule-contacts`).
- Mô hình đơn giản (MJX) được chấm ở CÙNG trạng thái với mô hình đầy đủ (`mjx-model-fidelity`).
- Sau mọi thay đổi thân: phát lại mọi cú leo tìm được VÀ kiểm trạng thái taught có xuyên tường không (`human-proportions-waist-drop`).
- Code sạch kiểu bài báo: comment "vì sao" ngắn, lịch sử vào `rl/HISTORY.md`; console huấn luyện không in chẩn đoán.
- Không commit/push `paper/`.

## Review Focus

1. Lật gương trái/phải với khớp chân (hip yaw, hip roll, ankle roll đổi dấu; pitch/knee giữ dấu) — `mirror_joints` sai thì một nửa tường huấn luyện học ngược. Test ở Task 2.
2. Chân chạm thanh của hàng dưới ngay lúc reset (họ 4/5: hàng đứng dưới chỗ treo) → tập "rơi" từ bước 0. Test `CLEAR` có chân ở Task 3.
3. Phép phát hiện chân chạm cho kết quả khác nhau giữa C và MJX ở cùng trạng thái → một bên kết thúc tập, bên kia không; hoặc chân lướt qua giữa hai bước điều khiển mà không bị bắt (kiểm ở mỗi substep vật lý, như K_FLIGHT). Test ở Task 4 và Task 5.
4. Incentive test với robot ~100 kg: treo yên phải vẫn rẻ hơn rơi. Test ở Task 4.
5. Mô-men liên tục (rated) khi treo lâu: chân giữ STOW + tay ôm 100 kg — `rl.eval --torque` phải báo đúng theo rated của ENCOS. Test ở Task 2 (RATED) và Task 8.

---

## Phase 1 — Mô hình sim của robot thật (D1)

### Task 1: `ROBOT=real` → `urdf/real/`

**Files:**
- Modify: `cad/src/lib/spec.py` (`ROBOT in ("v2", "full", "real")`, `OUT_DIR`)
- Create: `cad/tools/gen_real.py` — cây khâu từ `cad/src/real/*` (khung khớp lấy từ `real_layout.py` + `arm.arm_assembly` + `real_leg_view.leg`), khối lượng/quán tính từng solid (`cad/tools/massprops.py`), lưới va chạm (`<link>_col_<part>.stl` như v2), `_actuators.json` từ `cad/src/real/encos.py` + bảng spec đã chốt
- Modify: `urdf/_gen_scene.py`, `urdf/_gen_keyframe.py` (đọc `OUT_DIR`; keyframe đặt chân ở `STOW`, ctrl chân = STOW)
- Test: `cad/tools/check_full.py` thêm `real` (hoặc tham số model)

**Interfaces:**
- Produces: `urdf/real/{climbing_robot_floating.urdf, scene.xml, _actuators.json, meshes/}`; scene có đủ `enc_/vel_/tau_/lim_<joint>` cho 29 khớp, `imu_*`, `ft_*_L/R`, `grip_L/R`, site lidar `lidar_*` (3 Airy theo `real-robot-lidar-airy`), `occ_*` cho mọi geom va chạm, keyframe `hang_on_rung`.
- Thứ tự actuator: 17 của v2 (giữ tên) rồi `hip_{L,R}_{yaw,roll,pitch}, knee_*, ankle_*_pitch, ankle_*_roll` theo cây (yaw→roll→pitch).

Truyền động 4 khâu / thanh-tay quay mô hình hóa bằng khớp thẳng, `forcerange` = mô-men đỉnh × tỉ số **nhỏ nhất** trên dải (gối 1.04, hông roll 1.4, cổ chân 1.43). `# ponytail: tỉ số hằng, bảo thủ; thay bằng gear phụ thuộc góc nếu gối gần 135° quan trọng`.

- [ ] **Step 1: test** `check_full.py real`: mass ∈ [98.0, 102.5] kg; trái/phải đối xứng 1e-6; dải khớp đúng bảng §3 spec chốt; nu = 29; `nsensor = 86 + 12*4 (+ lidar thay đổi)`; keyframe treo 2 s không trượt (`_gen_keyframe.py --write` báo hooked).
- [ ] **Step 2: chạy, thấy FAIL** (`ROBOT=real` chưa tồn tại).
- [ ] **Step 3: viết `gen_real.py`**, sinh `urdf/real/`.
- [ ] **Step 4: chạy** `ROBOT=real .venv/bin/python cad/tools/check_full.py real` → PASS; `check_full.py arms_static` trên `urdf/real` in biên mô-men tay ở 101.8 kg (spec chốt yêu cầu đo lại) — ghi số vào spec chốt §1.
- [ ] **Step 5: self-collision + tư thế treo mọi bài** (`check_full.py stow` cho real): 9/9 móc, chân không chạm gì; tầm với `urdf/_reach.py`.
- [ ] **Step 6: commit** `urdf/real/`, `gen_real.py`, spec.

**Đã làm (2026-11-27):** `cad/tools/gen_real.py` tự chứa (không qua `lib.spec`, không sinh URDF — RL chỉ đọc `scene.xml`; URDF thêm khi cần ROS), `ROBOT=real urdf/_gen_keyframe.py --write` (chân STOW, ngón đóng -25° vì ngực tì tường đẩy thanh trượt khỏi môi móc mở), `check_full.py real` PASS: 102.77 kg (99.27 vẽ + 3.5 dây/ốc), trôi 0.47 mm/2 s, móc 573/783 N, chân cách tường/thanh 69 mm. `check_full.py real_arms` (đo trên mô hình thật, 25000 tư thế): biên đường leo khuỷu 1.21x, vai gập 1.19x, vai dạng 1.27x, cổ tay 1.17-1.20x, ngón 1.44x — thấp hơn số spec chốt suy ra từ mô hình 63.85 kg (khuỷu 1.34, vai gập 1.34); toàn hộp khớp vai gập/dạng 0.93-0.98x.

### Task 1b: dọn `urdf/full` (mục B)

- [ ] Regenerate `urdf/full` từ `spec.py` hiện tại (`check_full.py all`), keyframe có STOW; sửa bảng `urdf/README.md` và đoạn `README.md` cho khớp con số đo; ghi rõ "study model, không train". Commit.

## Phase 2 — `rl/` không phụ thuộc robot

### Task 2: chọn robot bằng một biến, mọi kích thước đọc từ mô hình

**Files:**
- Modify: `rl/__init__.py` (`ROBOT = os.environ.get('ROBOT', 'v2')`; `URDF = urdf/` hoặc `urdf/<ROBOT>/`; `SCENE`)
- Modify: `rl/estimator.py` (`JOINTS` = tên actuator bỏ `act_` của `SCENE`, đọc một lần; giữ assert thứ tự qpos)
- Modify: `rl/climb_task.py:70` (`SEN_SHAPE` từ `len(JOINTS)`), mọi `17` trong self-test → `NU = len(JOINTS)`
- Modify: `rl/mjx_task.py:153,1145`, `rl/mjx_scene.py:627`, `rl/train_ppo.py:208`, `rl/eval.py:109,193,339`
- Modify: `rl/eval.py:44` — `RATED` đọc `rated_Nm` từ `_actuators.json` theo tên khớp
- Modify: `rl/plan.py:417` — `neg` thêm `'hip_L_yaw','hip_R_yaw'` (hoặc `'_yaw'`)
- Modify: `rl/train_ppo.py:169` — `robot_stamp()` băm thêm `ROBOT` (v2: chuỗi băm cũ giữ nguyên)

**Interfaces:**
- Produces: `rl.ROBOT: str`, `rl.SCENE: str`, `rl.estimator.JOINTS: list[str]`, `rl.estimator.NU: int`.

- [ ] **Step 1: test** (thêm vào self-test của `rl/climb_task.py`): `ROBOT=v2` → `NU == 17`, obs_dim 145; `ROBOT=real` → `NU == 29`, obs_dim 193; `mirror_joints(mirror_joints(x)) == x`; với tư thế đứng ngẫu nhiên `q`, FK của `mirror_joints(q)` = FK(q) lật y (so vị trí bàn chân, móc, 1e-6).
- [ ] **Step 2: chạy, FAIL** với `ROBOT=real`.
- [ ] **Step 3: sửa** các file trên.
- [ ] **Step 4: chạy** `ROBOT=v2`: `python -m rl.climb_task`, `python -m rl.train_ppo --self-check`, `python -m rl.mjx_check task physics` (taskpolicy -b) → như trước; `robot_stamp()` v2 không đổi. `ROBOT=real`: `ClimbTask(1).reset()` chạy, obs 193.
- [ ] **Step 5: commit.**

**Đã làm (2026-11-27):** `rl.ROBOT` (`v2` | `real`), `rl.MODEL`, `JOINTS`/`NU` đọc từ scene, bài học sinh vào `urdf/real/lessons/`, `RATED` từ `_actuators.json`, `mirror_joints` đảo dấu mọi khớp `yaw` (test bắt được lỗi cũ: `calf_L` lệch 0.2 m), lidar lấy site `lidar_*` của robot (FOV vẫn Mid-360 tới Task 5b). `robot_check()` PASS cả hai; v2: `python -m rl.climb_task` OK, `train_ppo --self-check` OK; real: `ClimbTask(1)` obs 193, treo yên 2 s. Chưa chạy `rl.mjx_check` đầy đủ (chỉ import) — Task 5. Không cần đổi `robot_stamp`: scene khác thì băm khác.

## Phase 3 — Hằng số đo trên robot (đo lại, không gõ tay)

### Task 3: móc, tầm với, tường, bài học

**Files:**
- Modify: `urdf/climbing_env.py:8-15` — GRIP_BAND/SET/CLIFF, THROAT_X/Z, CAPTURE theo robot (dict theo `ROBOT`, v2 giữ số cũ), đo bằng phép thử pull-off trong `urdf/README.md` trên móc thật + ngón AK60-39
- Modify: `rl/estimator.py` `THROAT_PT`; `rl/climb_task.py` `GRIP_STOP` (= cạnh đóng của band + 3°), `SEAT_IN`, `MIN_SEP` nếu bề rộng móc đổi; `HOP_UP` = tầm với đo (`urdf/_reach.py`) + 0.09 như cũ
- Modify: `rl/walls.py:33` `HY` đọc từ keyframe; `CLEAR` kiểm cả thân chân (mọi geom robot, không chỉ tay)
- Modify: `rl/lessons.py` — keyframe từng bài (`_ry`, `FREE_PITCH` bài 4) đặt lại với robot mới, chân ở STOW
- Test: `python -m rl.lessons`, `python -m rl.walls`

- [ ] **Step 1: test**: `rl.walls` — với mọi họ ở level đầu và cuối, không thanh nào (trừ thanh treo) cách mọi geom robot < `CLEAR` lúc reset; `rl.lessons` — 9/9 bài treo yên 2 s, chân không chạm.
- [ ] **Step 2: chạy với ROBOT=real, ghi số FAIL.**
- [ ] **Step 3: đo + sửa hằng số; ghi số đo vào `urdf/README.md` (mục real).**
- [ ] **Step 4: chạy lại → PASS; ROBOT=v2 không đổi.**
- [ ] **Step 5: commit.**

**Đã làm (2026-11-27):** keyframe robot thật được settle trên miếng đệm bám của bài học (`rl.lessons.PAD`; không có nó, đệm cứng hơn đẩy robot lên 5 mm ở 0.2 s đầu), `FREE_PITCH` theo robot (thật -10.6°: lắc 1.9 mm/3 s), `rl.lessons` kiểm chân cách tường/thanh ở mọi tư thế bắt đầu (69-259 mm, 18/18 bài). Hằng số móc giữ nguyên: hình học móc trong khung móc trùng v2, lực giật tuột > 8000 N ở mọi góc khép (v2 ~5000), thanh nằm trong họng (24.9, ±2.5, -83.7) mm vs v2 (22.8, -83.2). Tầm với đo bằng cùng `urdf/_reach.py` (v2 vẫn 0.560): thật 0.846 → `HOP_UP` 0.94; `HY` 0.223 (kiểm với keyframe trong `robot_check`). SLAM của robot thật báo vị trí ngực (`SLAM_BODY`), không phải hông: anchor lắc 36 → 28 mm. Self-test `rl.climb_task` PASS cả v2 và thật (incentive test thật: treo yên -7.37 vs rơi -10). **Dời sang Task 5:** `rl.walls` (Checker dùng mô hình MJX đơn giản) chưa chạy được cho robot thật và phải kiểm cả chân.

**Tay ngắn 729 mm (2026-11-27, người dùng chốt):** `gen_real.py` sinh lại `urdf/real` (102.59 kg), keyframe settle lại; `check_full.py real` nay giữ treo trên miếng đệm như keyframe (trên móc trần trôi 6 mm/2 s — lỗi có từ 0688032), PASS 0.04 mm/2 s, chân cách 71 mm. Đo lại: tầm với 0.807 m → `HOP_UP` 0.90; `FREE_PITCH` -11.1° (lắc 1.4 mm/3 s, trùng trọng tâm dưới thanh 11.10°); `HY` 0.223 không đổi. Sửa gốc trong `ClimbTask.reset`: dốc ngón tay bắt đầu từ setpoint của keyframe (robot thật -25°, v2 0 nên v2 không đổi) — trước đó dốc từ 0 mở ngón ra rồi khép lại, robot còn nảy khi bộ lọc tư thế lấy mẫu đầu (lệch 5.8/8.3°): anchor ở góc tường lắc 40.6 → 13.0 mm. Phép kéo SLAM test cho robot thật 250 bước (150 bước chỉ trượt 15 mm < ngưỡng 20 mm của phép kiểm góc). `rl.lessons` 18/18, `rl.climb_task` PASS cả v2 và thật. Biên tay đo trên mô hình (`real_arms`): khuỷu 1.28x, vai gập 1.21x, vai dạng 1.31x, cổ tay 1.17-1.19x, ngón 1.44x. Kiểm lại Phase 1-3 sau khi sinh lại: keyframe trôi 0.086 mm/5 s, `check_full real` PASS, tầm với v2 vẫn 0.560, `rl.lessons` 18/18 cả hai robot (v2 không đổi), self-test `rl.climb_task` cả hai + `train_ppo --self-check` PASS (thật: incentive -7.66 vs rơi -10, anchor góc tường 13.0 mm, cảm biến 60 s lệch tối đa 27 mm); `urdf/real/real_hang.png` render lại.

## Phase 4 — Chân trong nhiệm vụ (D2)

### Task 4: hành động, luật chân chạm, thưởng, kiểm tra động cơ khuyến khích

**Files:**
- Create: `rl/legs.py` — `LegRig(m)` (capsule của mỗi khâu chân, trong khung thân, fitted như `mjx_scene._arm`; mọi geom va chạm của khâu chân phải nằm trong) và `leg_touch(xp, rig, xpos, xmat, rungs, walls) -> bool`: khoảng cách đoạn-đoạn capsule↔trục thanh < r_capsule + r_thanh, hoặc khoảng cách capsule↔mặt tường < r_capsule. Chỉ số học, `xp` = numpy hoặc jax.numpy (giống `rl/lidar.py`).
- Modify: `rl/climb_task.py` — kiểm `leg_touch` ở MỖI substep (cùng chỗ `_attached` đếm `_flight`); chạm → `terminated`, thưởng `FAIL_R`, `info['leg_touch'] = True`. Reset: ctrl chân = STOW từ keyframe. `ACT_SCALE` giữ 0.06 cho mọi khớp.
- Modify: `rl/mjx_task.py` — cùng luật, cùng hàm.
- Modify: `urdf/_gen_scene.py` (ROBOT=real) — geom khâu chân `contype=conaffinity` chỉ va chạm với robot (tự va chạm theo dải khớp), không với tường/thanh, để phép thử là hình học chứ không phải lực.
- Modify: `rl/climb_task.py` `K_EFFORT`, `K_FIGHT` — chuẩn hóa theo robot: `effort / tau_idle`, `fight / weight` với hệ số chọn sao cho v2 ra đúng số cũ (`K_EFFORT_REL = K_EFFORT * tau_idle_v2`). Chỉ làm nếu Step 2 fail.
- Mirror trong `rl/mjx_task.py` (cùng dòng: `effort` ở dòng 922)

**Không thêm** số hạng thưởng cho chân: route potential trả cho mọi đà/dời trọng tâm có ích. Thêm chỉ khi canary (Task 8) cho thấy chân không được dùng. Rủi ro đã biết: chạm = -10 có thể làm chính sách sợ cử động chân; Task 8 đo điều đó.

- [ ] **Step 1: test** (self-test hiện có của `rl.climb_task`, ROBOT=real): incentive test — treo yên hết bài 1 rẻ hơn rơi; ledger trên một cú leo tham chiếu (`reward-audit-right-motions`): lợi nhuận dương; treo ở mọi bài với chân STOW → `leg_touch` False 2 s; đưa gối vào tường bài 1 (đặt setpoint hip pitch -90°, knee 0) → kết thúc trong ≤ 1 bước điều khiển, `info['leg_touch']`; `leg_touch` False ở mọi trạng thái của 19 tham chiếu mới (sau Task 6).
- [ ] **Step 2: chạy, xem phần nào FAIL** (dự kiến: incentive test vì phạt effort ~4x).
- [ ] **Step 3: sửa tối thiểu** (chuẩn hóa ở trên), C và MJX cùng dòng.
- [ ] **Step 4: PASS cả v2 (số cũ) và real.**
- [ ] **Step 5: commit.**

**Đã làm (2026-11-27):** `rl/legs.py`: mỗi geom chân là khối lồi bao quanh nó (mặt phẳng của convex hull, gộp pháp tuyến trong 12°: 948 → ≤132 mặt, nhô ra ≤ 3.6 mm ở góc; trụ = lăng trụ 16 cạnh). Tường = mặt phẳng qua mặt trong (`wall_faces`, cùng luật `mjx_scene._layout`, nay dùng chung): chạm khi một đỉnh vượt qua. Thanh = đoạn trục + bán kính: Cyrus-Beck với các mặt đẩy ra một bán kính (đúng ở mặt, sớm ≤ 6 mm ở cạnh). Walls/rungs được đưa vào khung thân chân (matmul, không einsum): C 3.8 ms/bước vs 2.6 không kiểm. `ClimbTask._attached` kiểm mỗi substep; chạm → `reason='leg_touch'`, `info['leg_touch']`, tính như rơi (FAIL_R + refund), không bao giờ là success; blowup vẫn ưu tiên. MJX: `MjxClimb._leg_touch` cùng hàm (jax.numpy) trong `physics` và `step_batch`, `REASONS[7]='leg_touch'`, `update(..., leg=)`; `mjx_check` truyền `t._leg_hit`. Rig đọc từ robot đầy đủ (`LegRig(m, src)`), v2 không có chân → không kiểm gì. Không chuẩn hóa K_EFFORT/K_FIGHT (incentive test thật PASS: -7.66 vs rơi -10). Tests: `python -m rl.legs` (hình trụ tổng hợp: chạm tường/thanh trong 2 mm; ROBOT=real: numpy = jax ở 61 góc hông, bàn chân chạm tường từ +10° — khoảng cách MuJoCo thật -1.7 mm ở đó); `rl.climb_task` ROBOT=real: 18/18 bài treo 2 s chân không chạm, gối vung về trước kết thúc ở bước 8 (-10.01), bước trước chân còn cách 8 mm (MuJoCo), cuối -35 mm. Rủi ro: 300 bước ngẫu nhiên kết thúc 5 lần vì chân chạm — Task 8 đo xem chính sách có sợ cử động chân không. Còn lại cho Task 5: chạy `mjx_check` trên robot thật (C vs MJX cho `leg_touch`), tham chiếu 19 cú leo (Task 6).

## Phase 5 — MJX

### Task 5: MJX cho robot thật — không thêm cặp va chạm cho chân, độ trung thực, tốc độ

**Files:**
- Modify: `rl/mjx_scene.py` — robot thật: capsule thay thế cho tay/móc theo cách hiện có (khâu tay mới to hơn); chân KHÔNG có `pair` với tường/thanh (D2: chỉ `rl/legs.py` hỏi khoảng cách); bỏ assert `nu == 17` (Task 2)
- Modify: `rl/mjx_check.py` — `model`/`task`/`physics` chạy cho ROBOT=real; thêm vào bộ trạng thái chấm vài trạng thái chân sát tường/thanh (trong và ngoài ngưỡng 5 mm)
- Test: `python -m rl.mjx_check model task physics warp dr`

- [ ] **Step 1: test**: cùng trạng thái (seeded): `leg_touch` của C và MJX trùng nhau 100 %; bài 1,2,4,7 open-loop như bảng hiện có của `mjx_check`; lực móc↔thanh trong ngưỡng hiện nay.
- [ ] **Step 2: FAIL (ROBOT=real chưa có trong mjx_scene).**
- [ ] **Step 3: thêm stand-in tay cho robot thật, nối `leg_touch` vào bước MJX.**
- [ ] **Step 4: PASS; đo fps và byte/env/substep (`mjx-throughput-bandwidth`), chọn ENVS; Warp tự chọn chỉ khi đúng + nhanh hơn.** Chạy trên box GPU.
- [ ] **Step 5: commit.**

**Đã làm (2026-11-27, chạy trên CPU):** `rl.mjx_scene` dựng robot thật: geom chân bị xóa (không cặp nào với tường/thanh — D2), capsule tấm chắn lidar không tên được đặt tên và ghép với thanh, cổ tay không có tấm "web" thì bỏ; thêm hộp quanh hull chính của đùi/cẳng/bàn chân, ghép chân trái với chân phải (`LEG_SELF`, box-box): ở cùng 1200 trạng thái ngẫu nhiên không bỏ sót lần chạm nào của robot đầy đủ (31 %), báo thừa 9 % (hộp nhô ra khỏi hull: chân bị giữ xa nhau sớm, không xuyên qua). 734 cặp (v2 919). Mô hình v2 sinh ra giống hệt từng byte. `rl.legs.wall_faces` đọc đúng tường mặt phẳng (cảnh rút gọn) — trước đó C báo chân chạm sai. `ClimbTask` lấy geom chân từ robot đầy đủ (`_full_robot`). `MjxClimb._secure` dốc ngón từ setpoint keyframe như `ClimbTask.reset` (lệch 42 → 0.03 mrad). Fixtures theo robot (`rl.FIXTURES` = `rl/fixtures/real` cho robot thật): chưa có chính sách/tham chiếu → `mjx_check` bỏ qua có thông báo (stall check, lực đầu thanh). `rl.walls.Checker` kiểm chân cách thanh/tường CLEAR ở tư thế đầu và tại đích; `_goals_from` và bậc họ 5 cộng `2(HY-0.157)` (v2 +0.0 đúng từng bit); họ 8 robot thật bắt đầu 0.45 m (chân STOW chạm tường sau tới 0.40). Kết quả robot thật: `mjx_check task` PASS (10 trạng thái chân chạm, C = MJX); `physics` PASS (treo 0.03 mrad, trượt C=MJX 10.3 mm, contacts ≤ 17 < 24) — ngưỡng lực móc một bước theo robot: 5 % tải treo (tấm chắn ngực nằm trên tường ở 0 mm, ~170 N đổi chỗ giữa tấm chắn và móc khi trạng thái lệch 1e-4), khớp chân chấm riêng (p90 < 5e-3); `model` bài 1, 2 PASS (khớp p50 2.3e-3, móc/thanh và ngực/tường trùng 100 %), cặp chân chấm chỉ theo bỏ sót. **Tay và hông (đã sửa):** capsule tay kiểu v2 (`_arm`, ARM_Q 75) lệch hull 4-7 mm ở chỗ hàng thanh dưới chỗ treo tì vào (cẳng tay MJX chạm khi thật không chạm 17.6 %, cánh tay trên MJX bỏ sót 21.8 % lần thật tì 116-148 N; một bước lệch 1.4e-2 rad). `rl/mjx_fit.py` (`ROBOT=real python -m rl.mjx_fit` → `urdf/real/mjx_arm_fit.npz`) khớp 3 capsule mỗi khâu tay, từng bên riêng, theo khoảng cách hull tới thanh trên chính các hàng thanh dưới chỗ treo (0.30-0.55 m, seed khác phép kiểm) + 1/3 đường ngẫu nhiên, đầu capsule trong hộp khâu ±2 cm: bề mặt p10..p90 cẳng tay -1.8..+1.0, cánh tay trên -2.4..+2.8 mm; chạm lệch 1.7 % / 3.4 %. Hông: hai khâu xoay hông chạm nhau (29 % trạng thái ở hàng 0.45 m) mà MJX không có cặp; hộp quanh hull hông to 3x (chồng 11.7 mm lúc treo) → 2 capsule mỗi bên khớp theo lưới 41×41 góc yaw (hông chỉ phụ thuộc 2 góc đó): 121/1681 cặp góc chạm, capsule bỏ sót 0, thừa 0. `mjx_check model` robot thật PASS: bài 1/2 khớp 2.3e-3; hàng 0.35/0.45/0.55 m: 5.9/6.5/5.4e-3 rad, thân 0.79/0.35/0.35 mm — ngưỡng robot thật 8e-3 rad / 1.0 mm (v2 giữ 5e-3/0.5): phần còn lại là tiếp xúc ở 0 mm bật/tắt dưới tải 4x v2; capsule cũ (1.4e-2/1.23) vẫn trượt. 786 cặp (v2 919). `mjx_check model` v2 trên nhánh PASS (bài 1/2 trùng `main`: 1.4e-3/1.5e-3; hàng dưới 1.2-1.5e-3). Lỗi có sẵn trên `main` (không sửa ở main): dáng win17 không còn đặt móc nào sát đầu thanh từ khi dựng lại robot v2, phần lực đầu thanh của `check_model` sập (`IndexError`) — trên nhánh nó in ra và bỏ qua. **Phải chạy trên GPU:** fps, byte/env/substep, `warp`, `dr`.

**Task 5b đã làm:** `lidar.Rig` chọn FOV/tầm theo loại (Mid-360 / Airy: bán cầu, 0.1-30 m); `python -m rl.lidar` so `visible` với tia `mj_ray` của MuJoCo ở mọi bài: v2 96.3 %, thật 96.5 % (trước khi tách hình che: 81.8 % — `gen_real.occ_boxes` chia hộp che theo k-means, hộp chữ L của humerus che thừa 26 ô). Self-test vùng mù nón chỉ cho Mid-360.

### Task 5b: lidar 3 Airy (D4)

**Files:** `rl/lidar.py` (`NAMES`, `FOV_COS` theo robot: Airy 360 × 90° bán cầu, tầm 0.1-30 m, `SCAN_HZ` 10), `urdf/_gen_scene.py` (site `lidar_*` cho real).
- [ ] Test: `rl.climb_task` self-test — ở tư thế treo mỗi bài, số ô thanh nhìn thấy khớp `cad/tools/lidar_airy_study.py` (±1 ô); `mjx_check task` lidar khớp C chính xác như hiện nay. Sửa, PASS, commit.

## Phase 6 — Tham chiếu (rsi) cho robot mới (D5)

### Task 6: tìm lại 19 cú leo, dựng lại `rsi.npz`

**Files:** `rl/plan.py` (CEM; `MOV` loại khớp chân khi D5 = STOW), `rl/rsi.py` (`REFS`, `DROPPED`, `TAUGHT*`), `rl/fixtures/climb_*.npz`

8 cú "taught" (ghi từ policy v2) không thể ghi lại → tìm bằng CEM như các cú khác (IK-seed như `f8-f9-references`); cú nào CEM không ra thì vào `DROPPED` và họ đó học không có tham chiếu ở run đầu, rồi ghi lại từ policy mới (cách cũ).

- [ ] **Step 1: test** `python -m rl.rsi` (đã có): mọi cú leo phát lại qua trên C và MJX+Warp open loop, không trạng thái nào có chân/thân xuyên tường > 5 mm, bảng frontier dựng được (chia khúc 256 hàng, `rsi-table-build-oom`).
- [ ] **Step 2: FAIL (fixtures 24 chiều).**
- [ ] **Step 3: CEM từng họ 3→7 trên box GPU** (một tiến trình mỗi lúc nếu chạy Mac), mirror bằng `mirror_fixture`; HILL như cũ.
- [ ] **Step 4: PASS; ghi số cú leo/starts/states vào commit message.**
- [ ] **Step 5: commit.**

**Đang làm (2026-11-28):** `rl.plan` cho robot thật: CEM chỉ tìm 15 khớp tay+eo (chân giữ STOW theo D5), `HY` và khoảng cách hai đích (họ 5, họ 9) theo robot (v2 +0.0), chain ghi vào `out/plan_real/` (không đè `out/plan/` của v2). Kế hoạch mới cho các cú v2 từng "taught": `f3x2r20/25/35/40` (hai hàng lên), `f5d30`/`f5md30` (chuỗi `_f9` qua khe 0.10 m xuống 0.30 m). Họ 7 (sang tường bên) chưa có kế hoạch pha — v2 cũng chưa từng tìm ra bằng search. **Chạy thử trên Mac** (`ROBOT=real python -m rl.plan search f3r20 --hill 2 --seed 42 --iters 80 --workers 4`, 4 nhân E): pha 0 (tay trái lên trên hàng 0.20 m) dừng ở objective 0.106 (cần < 0.05) sau ~3 giờ — v2 cũng có seed dừng ở pha này (0.128). Không khả thi trên Mac → chạy trên box GPU (CPU nhiều nhân), mỗi cú vài seed song song:
  - `f3r20 --hill 2` (seeds 42-49, --iters 150), rồi `f3r25 --init <f3r20 tốt nhất>`, `f3r30 --init f3r25`
  - `f3x2r20 --init f3r20`, `f3x2r25 --init f3r25`, `f3x2r35`, `f3x2r40 --init f3x2r35`
  - `f4r20 --hill 2`, `f4r30 --init f4r20`, `f4r40 --init f4r30`, `f4x2r40 --init f4r40`
  - `f5d30` (+ `fixture`, rồi `mirror` hoặc `f5md30`), `f6r30 --hill 2`, `f6r40 --init f6r30` (+ `mirror`)
  - mỗi chain tốt nhất → `ROBOT=real python -m rl.plan fixture out/plan_real/<chain>.pkl climb_<tên>` (vào `rl/fixtures/real/`), rồi `ROBOT=real python -m rl.rsi`

**Bản robot hoàn thiện (2026-12-05, người dùng cập nhật CAD):** `gen_real.py` sinh lại `urdf/real` — 120.93 kg (bàn tay +0.36 kg, móc +0.25 kg mỗi bên: chốt/bánh cóc ngón; khoang nguồn sau; khuỷu -100..0), hai keyframe (`hang_on_rung` trên móc trần, `hang_with_pad` trên đệm bài học). Đã kiểm và sửa lại mọi phase:
- Phase 1: `check_full real` giữ treo bằng `hang_with_pad` (trôi 0.12 mm/2 s, chân cách 93 mm), khối lượng 120.9276; `real_ankle`, biên tay ≥ 1.32x.
- Phase 3: `FREE_PITCH` -13.6° (lắc 1.1 mm/3 s; -12.85 cũ lắc 26 mm); tầm với 0.655-0.697 m (seed 0-3; tư thế tốt nhất cũ nay chỉ lên 0.72 với trọng tâm 10 mm dưới móc) → `HOP_UP` 0.79; `HY` 0.208 (đo trên `hang_with_pad`; `robot_check` đọc `hang_qpos()` chứ không key 0); `ft_check` (cảm biến lực ghép) chấm trung vị giây thứ 2 (~30 N / 2.4 N.m — treo rung ở móc làm một bước lệch tới 88 N).
- Phase 4/5: `rl.lessons` 18/18; `rl.climb_task` PASS; `rl.legs` PASS (bao chân nhô ≤ 10.7 mm); lidar 84.0 → 95.8 %: hộp che lòi ra ngoài hull ở góc (bắp tay, bàn tay) → `lidar._clips` cắt mỗi hộp bằng ≤ 8 mặt hull của nó (chỉ robot thật); `rl.walls`: họ 8 bắt đầu 0.60 m (lưng sâu hơn: 0.50 dùng được 0/30 tường). MJX: hộp chân = hộp thể tích nhỏ nhất (hộp PCA của đùi/bắp chân lồng nhau 34/17 mm lúc treo); keyframe của scene đơn giản = `hang_with_pad` (lệch 3 mrad → treo C/MJX lệch 9 mrad); `_secure` và phép so một bước đi qua bộ chặn chân như C; `mjx_fit` fit lại tay/hông và thêm thanh thân (`_rods`: hộp thân dài ra 364 mm phía sau, thanh trước chạm hàng dưới sai 8 %). `mjx_check task physics model` PASS (treo 0.03 mrad, một bước p90 7.5e-4 rad, hàng 0.35/0.45: p50 4.9/4.0e-3 rad). Hàng 0.55 m không còn chấm cho robot thật: thân kẹt vào nó và tường (4.4 kN), `rl.walls` không bao giờ đặt hàng ở đó.
- Còn lưu ý: thanh upper_arm nằm trong hình thật 12-29 mm ở 12 trạng thái hàng 0.35 (gộp mọi hàng vẫn p10 -0.9 mm); lực ghép theo trục y của móc ~ cỡ chính tín hiệu (±50 N) khi treo rung.
- **Nguồn gọn (2026-12-06, người dùng quyết định):** bỏ kệ điện sau lưng và tấm gá cầu chì trên pin (contactor GX12BA, Class T, shunt 8255, MIDI + USCC1I trên ray DIN, hộp rơ-le Pilz, nút XB5). BMS trong pin là công tắc chính (MOSFET, precharge, ngắt quá dòng, cầu chì 58 V trong vỏ); `torso.POWER_LAYOUT` còn bo chia nguồn 120 × 85 × 25 mm trong ngực (công tắc MOSFET bus động cơ + precharge, 6 cầu chì trên bo, cảm biến dòng Hall, chopper) và nút E-stop 16 mm dưới nút nguồn. `check_real_power_bay.py` viết lại (không giao, đường rút pin thông), `check_real_bay_arm.py` 72 tư thế mỗi tay không chạm, eo ±45° không chạm. Robot **116.09 kg** (-4.84). Đo lại: `FREE_PITCH` -12.9° (lắc 1.1 mm/3 s; -13.6 cũ lắc 24 mm); tầm với 0.655-0.707 → `HOP_UP` giữ 0.79; họ 8 lại bắt đầu từ 0.45 m (0.42 dùng được 10/30, 0.46 15/30); lidar 95.8 %; `mjx_fit` thân 34.0 → 4.4 mm. Đạt: `check_full real` (trôi 0.06 mm), `rl.lessons`, `rl.climb_task`, `rl.legs`, `rl.walls`, `rl.mjx_scene`, `mjx_check task/physics/model`; v2 `climb_task`, `walls`. Bo nguồn KiCad (`electrical/onboard/power`, còn Pilz/GX12) chưa vẽ lại.
- **Tay cầm (2026-12-06, người dùng yêu cầu):** dầm neo hạ từ (-118, 550) xuống `torso.ANCHOR` (-150, 470): cách tấm lưng 40 mm để lùa ngón tay, ngay trên pin (đỉnh pin lúc nâng để rút là 431, đáy dầm 451); giữa là thanh tròn Ø30 dài 134 mm, hai đầu vuông 22 mm bắt vít M16 + chốt vào tai, vẫn giữ lỗ Ø17 móc dây. Tai khung hạ theo (gốc z 440..500). Nút E-stop dời lên z 508. `check_real_anchor.py` đọc `ANCHOR` (cần ngsolve, máy này không có) → so bằng FEA voxel `real_fea.py`, tải 3531.6 N như cũ: dầm p99.5 12.1 → 24.4 MPa (đỉnh 59), tai khung ca ngang 52.9 → 54.8 MPa (đỉnh 293 → 95, võng 0.34 → 0.49 mm). Rút pin thông, 72 tư thế mỗi tay không chạm, eo ±45° không chạm. Robot 116.01 kg; `FREE_PITCH` -12.9 giữ nguyên (lắc 1.1 mm); lidar 95.8 %; họ 8 không đổi; mọi kiểm tra robot thật đạt.
- **Chồng bo 12 V trong ngực (2026-12-23, người dùng duyệt):** DC-DC CQB100W-48S12-C áp sàn ngực, bo 12 V trên nó, hai bo MCU trên cùng; tấm đáy thêm 6 lỗ M3. `urdf/real` tạo lại, robot **115.64 kg** (-0.39). `FREE_PITCH` -12.9 giữ nguyên (lắc 1.1 mm). Lỗi tìm ra khi kiểm: hình va chạm rút gọn của bàn tay (24 thanh quanh động cơ ngón, bán kính 40 mm) không bọc vỏ bàn tay mới (nhô tới 122 mm), thanh xuyên qua vỏ ở 8.4 % trạng thái; nay `ARM` của robot thật có thêm `wrist_dev`, 3 capsule khớp bằng `rl.mjx_fit` (mỗi hướng p90 1.8 mm), lệch còn ~1 %. v2 không đổi từng byte. Đạt: `check_full real`/`real_arms` (biên thấp nhất 1.42x), `power_budget`, tầm tay 72 tư thế, `rl.lessons/climb_task/legs/walls/lidar/mjx_scene`, `mjx_check self/task/model/physics/dr/warp`, `train_ppo --self-check`. `rsi.check` chưa đạt: đường leo mẫu cũ `climb_f4_r20` tuột ở 11 s trên cả hai mô hình; `rl.plan all` tìm lại cả 14 đường trên máy thuê. Độ bền khung ngực với 6 lỗ mới (`real_stress.py chest`): 54 MPa khi treo hai tay, 42 MPa khi một tay hứng 3 lần trọng lượng, cho phép 260; ngay mép lỗ nhiều nhất ~175 MPa (ứng suất quanh lỗ x1.4, x4 cho tập trung ứng suất). `real_fea.py` trước đó không hội tụ ở khung ngực, nay có bộ giải hai mức; gối đỡ đặt đúng vòng ngoài ổ lăn eo (trước giữ cả mặt sàn nên không thấy sàn chịu lực).

- **Chạy cả loạt (2026-12-07):** `ROBOT=real python -m rl.plan all` chạy cả danh sách trên (`plan.CAMPAIGN`, mỗi plan 4 seed, `--hill 2`, 150 vòng), mỗi plan chờ plan nó khởi từ; chọn chain đồi thấp nhất mà phát lại qua (`rsi.replay`), mirror họ 5/6 (hỏng thì tìm plan mirror), rồi `rl.rsi`. Chain cũ hơn `urdf/real/scene.xml` không tính. `rl.rsi` bỏ qua cú leo chưa có (họ đó học từ tư thế treo). Máy chỉ CPU: `CPU_ONLY=1 bash rl/gpu_setup.sh`.

## Phase 7 — Kiểm toàn bộ trước khi chạy

### Task 7: preflight cho ROBOT=real

- [ ] `rl/gpu_run.sh` / `rl/paper_run.sh` truyền `ROBOT`; preflight in robot + khối lượng ở dòng đầu log.
- [ ] Chạy đủ: `rl.lessons`, `rl.walls`, `rl.climb_task`, `rl.rsi`, `rl.mjx_check task physics warp dr`, `train_ppo --self-check` — cả `ROBOT=v2` (không đổi) và `ROBOT=real`. Commit.

## Phase 8 — Canary và đo việc dùng chân

### Task 8: canary FAMILIES=1-7 ~300M bước, ROBOT=real

**Files:** `rl/mjx_task.py` / `rl/train_ppo.py` — thêm vào `metrics.jsonl` (không in console): công suất khớp chân trung bình, tỉ lệ tập kết thúc vì `leg_touch`, tỉ lệ bước khớp vượt rated (theo `RATED` mới).

- [ ] Chạy trên GPU; đọc `metrics.jsonl` ở 50M/150M/300M (không mô phỏng lại trên Mac).
- [ ] Tiêu chí: các họ 1-3 lên level như gpu14 trên v2 hoặc giải thích được; chân được dùng (công suất chân > mức giữ STOW trên họ 3-7). Nếu chân chỉ giữ STOW: thử std khởi tạo riêng cho khớp chân trước khi thêm số hạng thưởng.
- [ ] `rl.eval --torque` trên snapshot tốt nhất: tỉ lệ bước vượt rated từng khớp (yêu cầu `real-robot-design-order`).

## Phase 9 — Tài liệu

- [ ] Trên nhánh `legs-full-robot`: `README.md`, `urdf/README.md` (mục real, số đo thật), `rl/README.md` (cách chọn robot), `rl/HISTORY.md` (vì sao đổi). `main` và bài báo giữ v2 (`paper-v1`), không đụng `paper/`.

## Để sau (thêm)

- Cho chân tì tường / đứng lên thanh (D2 rộng hơn): cần cặp va chạm chân trong MJX, đo lại độ trung thực, và quyết định lại luật rơi/K_FLIGHT.

---

## Để sau (YAGNI, ghi lại để không quên)

- SLAM FAST-LIO2 với Airy (`slam/sim_mid360.yaml` → Airy), lặp lại phép thử tường phẳng (`fastlio-degenerate-wall`).
- Bài học bắt đầu từ mặt đất / leo lên bục (cần sàn trong scene và luật thành công mới).
- Tỉ số truyền phụ thuộc góc cho gối/cổ chân/hông roll.
- Đi bộ/chạy (spec chốt: chạy chưa chứng minh).

## Ước lượng

| phase | việc | máy |
|---|---|---|
| 1 | lớn nhất: URDF từ CAD thật | Mac (CAD), vài ngày |
| 2-4 | sửa code + test | Mac, 1-2 ngày |
| 5 | MJX + đo fps | GPU, ~1 ngày |
| 6 | CEM 19 cú leo | GPU, 1-3 ngày |
| 8 | canary 300M | GPU, ~1-2 ngày |
