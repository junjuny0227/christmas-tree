# christmas-tree

ASCII 문자로 그리는 3D 크리스마스 트리 애니메이션 (numpy + pygame-ce).

```sh
uv run christmas-tree                                  # 창 띄우기 (Space 일시정지, R 처음부터, Esc 종료)
uv run christmas-tree --snapshot out.png --at 13.5     # 특정 시각 한 프레임만 PNG로 저장
uv run christmas-tree --cols 110 --rows 48 --font-size 12   # 창 크기 조절
```

## 구조

| 파일 | 역할 |
|---|---|
| `geometry.py` | 점 구름 샘플러 (구, 원판, 원기둥, 상자 면, 별) |
| `scene.py` | 트리·러그·별·리본·선물·오너먼트 조립, 등장 타임라인, 눈 |
| `renderer.py` | 투영 → 셰이딩 → 셀 z-buffer → 글리프 아틀라스 합성 |
| `app.py` | 카메라 경로, pygame 루프, CLI |

등장 순서는 `scene.py` 상단 `*_T0` 상수로 조정합니다.
