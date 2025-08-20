import numpy as np

def find_perpendicular_points(A, B, P, s):
    # 方向ベクトルを計算
    direction_vector = np.array(B) - np.array(A)

    # 正規化して、垂直な方向ベクトルを計算
    perp_vector = np.array([-direction_vector[1], direction_vector[0]])
    perp_vector_normalized = perp_vector / np.linalg.norm(perp_vector)

    # 点Pから距離sの2点を計算
    point1 = P + perp_vector_normalized * s
    point2 = P - perp_vector_normalized * s

    return point1, point2

# ランダムな点A, B, Pを生成
A = (0.0, 1.0)
B = (1.0, 0.0)
P = (0.5, 0.5)
s = 2.0**0.5 / 2  # 距離s

# 計算を実行
point1, point2 = find_perpendicular_points(A, B, P, s)
#print(point1, point2)
print(type(point1.tolist()))