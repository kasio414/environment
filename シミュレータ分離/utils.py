import settings
import coord_conv
import math
from typing import TypeAlias
import osmnx
import matplotlib.axes
import numpy as np

coord_ll: TypeAlias = tuple[float, float] | list[float]  # [130.452, 33.583] や (130.452, 33.583) のような経度, 緯度の組み合わせ llはLatLonの意
coord_xy: TypeAlias = tuple[float, float] | list[float]  # [58932.8933, 1210.1449] や (58932.8933, 1210.1449) のようなxy座標

class xyCoord:
    def __init__(self, coord: coord_xy):
        # coordはタプルとして保存
        self.coord = tuple(coord)

    @property
    def xy(self) -> coord_xy:
        return self.coord

    @property
    def latlon(self) -> coord_ll:
        a, b = coord_conv.calc_lat_lon(self.coord[1], self.coord[0], settings.origin[1], settings.origin[0])
        return (b, a) # [経度, 緯度]で返す

class llCoord:
    def __init__(self, coord: coord_ll):
        # (longitude, latitude)...(経度, 緯度)
        self.coord = tuple(coord)

    @property
    def xy(self) -> coord_xy:
        a, b = coord_conv.calc_xy(self.coord[1], self.coord[0], settings.origin[1], settings.origin[0])
        return (b, a) # x, y座標が反転してるので戻す

    @property
    def latlon(self) -> coord_ll:
        return self.coord

# 二点間(xy座標)の距離を返す関数
def distance_between(coord1: coord_xy, coord2: coord_xy) -> float:
    return math.sqrt((coord1[0] - coord2[0])**2 + (coord1[1] - coord2[1])**2)

# ベクトルとx軸の正の部分が成す角度の値を度数法で返す関数
def calc_angle_from_vec(x: float, y: float) -> float:
    # ベクトルとx軸の正の部分が成す角度を計算
    angle = math.atan2(y, x)

    # 角度が負の場合は、360度を加えて0から360の範囲に変換
    if angle < 0:
        angle += 2*math.pi

    # ラジアンから度に変換
    angle_degrees = math.degrees(angle)

    return angle_degrees

# uとvから角度を度数法(0°~360°)で返す関数
def uv_to_rot(u: coord_xy, v: coord_xy) -> float:
    delta_x = u[0] - v[0]
    delta_y = u[1] - v[1]
    return calc_angle_from_vec(delta_x, delta_y)

#
def total_distance_from_coords(coords: tuple[coord_xy, ...] | list[coord_xy]) -> float:
    assert len(coords) > 1, "Error: Length of \"coords\" must be more than one."

    total_travel_distance = 0.0
    for i in range(len(coords) - 1):
        total_travel_distance += distance_between(coords[i], coords[i+1])

    return total_travel_distance

# 2点をcoord_xyで指定し、その2点に対応するノード同士を結ぶ最短経路の総距離を返す関数
def shortest_path_distance(coord1: coord_xy, coord2: coord_xy, G):
    c1 = xyCoord(coord1)
    c2 = xyCoord(coord2)
    c1_id = osmnx.nearest_nodes(G, c1.latlon[0], c1.latlon[1])
    c2_id = osmnx.nearest_nodes(G, c2.latlon[0], c2.latlon[1])
    route = osmnx.shortest_path(G, c1_id, c2_id)
    for i, node_id in enumerate(route):
        node = llCoord((G.nodes[node_id]["x"], G.nodes[node_id]["y"]))
        route[i] = node.xy

    return total_distance_from_coords(route)

# latlon座標を受け取って、グラフ上でその座標に一番近いノードのxy座標とノードidを返す関数
def ll_nearest_node(coord: coord_ll, G) -> tuple[coord_xy, int]:
    cd = llCoord(coord).latlon
    node_id = osmnx.nearest_nodes(G, cd[0], cd[1])
    node_coord = llCoord((G.nodes[node_id]["x"], G.nodes[node_id]["y"])).xy

    return node_coord, node_id

# 度数法で2つの角度の間の差(0°~180°)を計算する関数
def degree_diff(angle1: float, angle2: float) -> float:
    # Normalize the angles to the range of [0, 360)
    angle1 = angle1 % 360
    angle2 = angle2 % 360

    # Compute the absolute difference
    diff = abs(angle1 - angle2)

    # If the difference is greater than 180, subtract it from 360
    if diff > 180:
        diff = 360 - diff

    return diff

# 実数を上限と下限の間でクリップする関数
def clip(rn: float, l_bound: float, u_bound: float) -> float:
    if rn <= l_bound: return l_bound
    elif u_bound <= rn: return u_bound
    else: return rn

# ベクトルv1を何度回転させたらベクトルv2と角度が一致するかを-180°~180°で返す関数
def angle_between(v1: coord_xy, v2: coord_xy) -> float:
    dot_product = sum(x*y for x, y in zip(v1, v2))
    magnitude_v1 = math.sqrt(sum(x*x for x in v1))
    magnitude_v2 = math.sqrt(sum(x*x for x in v2))
    """ if magnitude_v1 == 0.0 or magnitude_v2 == 0.0:
        print(f"v1: {v1}, v2: {v2}") """
    cos_theta = dot_product / (magnitude_v1 * magnitude_v2)
    theta = math.acos(max(-1.0, min(1.0, cos_theta)))  # 数値誤差を考慮

    cross_product = v1[0]*v2[1] - v1[1]*v2[0]
    if cross_product < 0:
        theta = -theta

    return math.degrees(theta)

# ノードIDからxy座標を返す関数
def node_id_to_coord(node_id: int | list[int] | tuple[int, ...], G) -> coord_xy | list[coord_xy]:
    if isinstance(node_id, (list, tuple)):
        l = []
        for id in node_id:
            l.append(llCoord([G.nodes[id]["x"], G.nodes[id]["y"]]).xy)
        return l
    else:
        return llCoord([G.nodes[node_id]["x"], G.nodes[node_id]["y"]]).xy

def __is_within_ranges(angle, ranges):
    return any(start <= angle <= end for start, end in ranges)

def find_closest_angle_index(target_angle, angles, included_ranges):
    # 含める範囲内の角度だけをフィルタリング
    # included_rangesの例: [(-180, -90), (90, 180)]...(-180°から-90°、90°から180°までを含める)
    filtered_angles = [
        (index, angle) for index, angle in enumerate(angles)
        if __is_within_ranges(angle, included_ranges)
    ]

    if not filtered_angles:
        return None  # 含める範囲に角度がない場合

    # 最も近い角度を見つける
    closest_index, closest_angle = min(
        filtered_angles,
        key=lambda x: min(abs(x[1] - target_angle), 360 - abs(x[1] - target_angle))
    )

    return closest_index

def on_the_left_side(p1, p2, p3):
    """
    Check if p3 is on the left side of the line formed by p1 and p2.
    """
    return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0]) > 0

def sort_points_clockwise(points):
    """
    Sort points in clockwise order.
    """
    center = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return points[np.argsort(angles)]

def is_point_inside_convex_quadrilateral(quadrilateral, point):
    """
    Check if a point is inside a convex quadrilateral.
    """
    # Sort the quadrilateral points in clockwise order
    quad_array = np.array(quadrilateral)
    sorted_quad = sort_points_clockwise(quad_array)

    # Check if the point is inside the quadrilateral
    return (on_the_left_side(sorted_quad[0], sorted_quad[1], point) and
            on_the_left_side(sorted_quad[1], sorted_quad[2], point) and
            on_the_left_side(sorted_quad[2], sorted_quad[3], point) and
            on_the_left_side(sorted_quad[3], sorted_quad[0], point))


def find_perpendicular_points(A: coord_xy, B: coord_xy, P: coord_xy, s: float) -> tuple[coord_xy, coord_xy]:
    """
    点Aと点Bを繋ぐ線分L上の点Pがあり、点Pを通り線分Lに直交する直線上の点で、点Pからの距離がsとなる2点を計算する
    """

    assert s > 0.0, "Error"

    # 方向ベクトルを計算
    direction_vector = np.array(B) - np.array(A)

    # 正規化して、垂直な方向ベクトルを計算
    perp_vector = np.array([-direction_vector[1], direction_vector[0]])
    perp_vector_normalized = perp_vector / np.linalg.norm(perp_vector)

    # 点Pから距離sの2点を計算
    point1 = P + perp_vector_normalized * s
    point2 = P - perp_vector_normalized * s

    return point1.tolist(), point2.tolist()


def sort_points_into_rectangle(points: list[coord_xy] | tuple[coord_xy, coord_xy, coord_xy, coord_xy]):
    """
    4点の座標を四角形の頂点を構成する順に並び替え
    """
    # 中心点を計算
    center = [sum([p[0] for p in points]) / 4, sum([p[1] for p in points]) / 4]

    # 各点の角度を計算
    def angle_from_center(point):
        return math.atan2(point[1] - center[1], point[0] - center[0])

    # 角度によって点をソート
    points.sort(key=angle_from_center)

    return points


class RL_Coord():
    OUTPUT_RANGE = (-1.0, 1.0) # (-r, r)じゃないとこの関数機能しない。(0, r)とかにしたいならコード変更必須
    bottom_left = llCoord((settings.lon_range[0], settings.lat_range[0]))
    top_right = llCoord((settings.lon_range[1], settings.lat_range[1]))

    x_range = (bottom_left.xy[0], top_right.xy[0])
    y_range = (bottom_left.xy[1], top_right.xy[1])

    delta_x = x_range[1] - x_range[0]
    delta_y = y_range[1] - y_range[0]


    @classmethod
    def to_rl_coord(cls, coord: coord_xy) -> tuple[float, float]: # env内のx, yを(-1, 1)の範囲の値に変換する
        converted_x = -1.0 + (coord[0] - cls.x_range[0]) / cls.delta_x * (1 - (-1))
        converted_y = -1.0 + (coord[1] - cls.y_range[0]) / cls.delta_y * (1 - (-1))

        # assert (-1 <= converted_x <= 1) and (-1 <= converted_y <= 1), f"Error, to_rl_coord(), converted_x:{converted_x} converted_y:{converted_y}"

        return (converted_x, converted_y)

    @classmethod
    def from_rl_coord(cls, coord) -> coord_xy: # (-1, 1)の範囲の値をenv内のx,yに変換する
        # assert (-1 <= coord[0] <= 1) and (-1 <= coord[1] <= 1), "Error, from_rl_coord()"

        converted_x = cls.x_range[0] + (coord[0] - (-1)) / (1 - (-1)) * cls.delta_x
        converted_y = cls.y_range[0] + (coord[1] - (-1)) / (1 - (-1)) * cls.delta_y

        return (converted_x, converted_y)



import matplotlib.pyplot as plt
import matplotlib.patches as patches

def plot_triangle(ax: matplotlib.axes.Axes, rotation_degree=0, scale=1, position=(0,0), color="blue"):
    # 角度をラジアンに変換
    rotation_rad = np.radians(rotation_degree)

    # 二等辺三角形の頂点を計算（0度でx軸の正の方向を向く）, スケールを適用
    points = np.array([[1, 0], [-0.5, -0.5], [-0.5, 0.5]]) * scale

    # 回転行列を計算
    rotation_matrix = np.array([[np.cos(rotation_rad), -np.sin(rotation_rad)],
                                [np.sin(rotation_rad), np.cos(rotation_rad)]])

    # 各頂点を回転
    rotated_points = np.dot(points, rotation_matrix.T)

    # 位置を平行移動
    rotated_points += position

    # 三角形を描画し、その参照を保持
    #triangle = patches.Polygon(rotated_points, color=color, alpha=0.5)  # half-transparent blue
    triangle = patches.Polygon(rotated_points, color=color)
    ax.add_patch(triangle)

    return triangle, ax

def plot_triangle2(ax, rotation_degree=0, scale=1, position=(0,0), color="blue", arc_angle=0, arc_length=35, indicator_col="red"):
    # 角度をラジアンに変換
    rotation_rad = np.radians(rotation_degree)

    # 二等辺三角形の頂点を計算（0度でx軸の正の方向を向く）, スケールを適用
    points = np.array([[1, 0], [-0.5, -0.5], [-0.5, 0.5]]) * scale

    # 回転行列を計算
    rotation_matrix = np.array([[np.cos(rotation_rad), -np.sin(rotation_rad)],
                                [np.sin(rotation_rad), np.cos(rotation_rad)]])

    # 各頂点を回転
    rotated_points = np.dot(points, rotation_matrix.T)

    # 位置を平行移動
    rotated_points += position

    # 三角形を描画し、その参照を保持
    triangle = patches.Polygon(rotated_points, color=color, alpha=0.5)
    ax.add_patch(triangle)

    # 円を描画
    circle = patches.Circle(position, scale, fill=False, color="grey")
    ax.add_patch(circle)

    # 角度から円弧を描画
    arc_start_angle = rotation_degree + arc_angle - arc_length / 2
    arc_end_angle = rotation_degree + arc_angle + arc_length / 2
    arc = patches.Arc(position, scale*2, scale*2, angle=0, theta1=arc_start_angle, theta2=arc_end_angle, color=indicator_col)
    ax.add_patch(arc)

    return triangle, ax