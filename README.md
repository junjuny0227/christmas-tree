# christmas-tree

ASCII 문자로 그리는 3D 크리스마스 트리 애니메이션 (numpy + pygame-ce).
웹 버전: https://junjuny0227.github.io/christmas-tree/

```sh
uv run christmas-tree                                  # 창 띄우기 (Space 일시정지, R 처음부터, Esc 종료)
uv run christmas-tree --snapshot out.png --at 13.5     # 특정 시각 한 프레임만 PNG로 저장
uv run christmas-tree --cols 160 --rows 80 --font-size 8    # 창 크기 조절 (기본값: display.py)
uv run christmas-tree --theme kitty                     # 이스터에그 테마로 시작 (kitty / usagi)
```

## 이스터에그

창이나 웹 페이지에서 테마 이름을 입력하면 바뀌고, 같은 이름을 다시 입력하면 클래식으로 돌아옵니다.

- `kitty`: 핑크 트리, 선물 대신 헬로키티, 꼭대기는 키티 리본
- `usagi`: 파스텔 버터옐로 트리, 선물 대신 치이카와 우사기, 꼭대기는 우사기, 노란 깅엄 바닥

## 웹 버전

브라우저에서 [Pyodide](https://pyodide.org)로 같은 Python 코드(장면·래스터라이저)를 실행하고,
JS는 결과 문자 그리드를 canvas에 그리기만 합니다.

```sh
python3 scripts/build_web.py --serve   # site/ 빌드 후 http://localhost:8000
```

`main` 푸시 시 GitHub Actions(`.github/workflows/pages.yml`)가 GitHub Pages로 배포합니다.

## 구조

| 파일 | 역할 |
|---|---|
| `geometry.py` | 점 구름 샘플러 (구, 원판, 원기둥, 상자 면, 별) |
| `cloud.py` | 점 구름 + 등장 애니메이션(성장·튀어나오기·낙하·그려지기) |
| `scene.py` | 트리·러그·별·리본·선물·오너먼트·조명·눈 조립과 등장 타임라인 (테마를 받아 조립) |
| `themes.py` | 테마 데이터(색, 선물/꼭대기 장식 종류)와 테마 이름 입력 감지 |
| `kitty.py` | 헬로키티 피규어와 리본 점 구름 |
| `usagi.py` | 우사기 피규어와 꼭대기 얼굴 점 구름 |
| `stage.py` | 현재 테마의 장면 + 이스터에그 전환 (데스크톱·웹 공용) |
| `camera.py` | 카메라 경로 (다가오기 → 회전) |
| `display.py` | 기본 문자 그리드 크기·폰트 크기 (데스크톱·웹 공용) |
| `raster.py` | 투영 → 셀 z-buffer → 셰이딩 → 문자/글자색/배경색 그리드 (numpy만 사용) |
| `pygame_renderer.py` | 그리드를 글리프 아틀라스로 이미지 합성 (데스크톱) |
| `app.py` | pygame 루프, CLI |
| `web.py` + `web/` | Pyodide 진입점, canvas 그리기 (웹) |

등장 순서는 `scene.py` 상단 `*_T0` 상수로 조정합니다.
