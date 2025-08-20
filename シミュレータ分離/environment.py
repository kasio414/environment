from __future__ import annotations
import utils
from utils import coord_ll, coord_xy
import osmnx
import matplotlib.pyplot as plt
import math
import matplotlib.animation as animation
import matplotlib.axes
import matplotlib.figure
from sklearn.neighbors import KDTree
import numpy as np
import json
import random
from enum import Enum, auto
import itertools
import copy
import torch
import csv
#plt.rcParams["animation.ffmpeg_path"] = "C:\\Users/Horie/Downloads/ffmpeg-n6.0-latest-win64-gpl-6.0/ffmpeg-n6.0-latest-win64-gpl-6.0/bin/ffmpeg.exe"
plt.rcParams["animation.ffmpeg_path"] = "C:\\Users/ATM2/Downloads/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe"


class Mode(Enum):
    PUSHBACK_READY = auto()
    PUSHBACK = auto()
    RELEASE_PUSHBACK = auto()
    TAXI = auto()
    TAKEOFF_READY = auto()
    TAKEOFF = auto()
    LANDING = auto()
    DONE = auto()

    @staticmethod
    def to_onehot_vec(mode: Mode):
        match mode:
            case Mode.PUSHBACK_READY:
                return (0, 0, 0, 0, 0, 0)
            case Mode.PUSHBACK:
                return (1, 0, 0, 0, 0, 0)
            case Mode.RELEASE_PUSHBACK:
                return (0, 1, 0, 0, 0, 0)
            case Mode.TAXI:
                return (0, 0, 1, 0, 0, 0)
            case Mode.TAKEOFF_READY:
                return (0, 0, 1, 0, 0, 0) # TAKEOFF_READYはTAXIと同じ扱いにする
            case Mode.TAKEOFF:
                return (0, 0, 0, 1, 0, 0)
            case Mode.LANDING:
                return (0, 0, 0, 0, 1, 0)
            case Mode.DONE:
                return (0, 0, 0, 0, 0, 1)

class Aircraft:
    allowed_rot_pb = 90 # プッシュバック時は左右に90°ずつ動けるという意味
    allowed_rot_taxi = 150 # タキシング時は左右に150°ずつ動けるという意味
    velocity_pb = 3.0 # プッシュバック時の速度(一定) [m/s]
    MAX_V = 15.0 # タキシング時最高速度 15m/s = 54km/h
    LANDING_DEC = 1.55 # 着陸時、entry_thresholdを超えてからの減速度 -1.55m/s^2

    def __init__(self, coord: coord_xy, mode: Mode, dest_coord: coord_xy | None = None, u: coord_xy | None = None, v: coord_xy | None = None,
                 u_id: int | None = None, v_id: int | None = None, is_departure = True, rot = 0.0, spot: Spot | None = None, runway: Runway | None = None):
        self.coord: coord_xy = list(coord) # 座標はxyで持つ
        self.mode = mode
        self.velocity = 0.0 # xy成分に分ける必要ある？
        # self.acceleration = 0.0 # xy成分に分ける?
        self.next_coords: list[coord_xy] = []
        self.next_coords_ids: list[int] = []
        self.rotation = rot # 0°≦rot<360°
        self.time_since_appearance = 0.0
        self.is_registered = False
        self.dest_coord: coord_xy = [] if dest_coord == None else tuple(dest_coord) # 目的地の座標
        self.is_departure = is_departure # falseなら到着機
        self.u = u # 自分がいるエッジ端ノードの座標 (機首が向く方向)
        self.v = v # 自分がいるエッジ端ノードの座標 (機尾が向く方向)
        self.u_id = u_id # uのノードid
        self.v_id = v_id # vのノードid
        self.spot = spot # 使用スポット
        self.runway = runway  # 機体が使う滑走路
        self.tow_car_removal_remaining_time = 0.0 # トーイングカーの取り外しがあと何秒で終わるか
        self.standard_stay_time = 0.0
        self.reward_per_timestep = 0.0
        self.reward1 = False
        self.reward2 = False
        self.is_dead_end = False # タキシング中に行き止まりに行ってしまったかどうか

    def register(self, airport: Airport) -> None:
        """ 機体を空港に登録するメソッド """
        if not self.is_registered:
            airport.planes.append(self)
            self.is_registered = True

    def unregister(self, airport: Airport) -> None:
        """ 機体を空港から登録解除するメソッド """
        if self.is_registered:
            airport.planes.remove(self)
            self.is_registered = False

    def set_standard_stay_time(self, G) -> float:
        """
        機体の標準滞在時間を設定するメソッド
        """
        if self.is_departure: # 離陸機の場合
            # 初期位置からrunwayのstarting pointまでの最短経路の総距離を標準走行速度(10 m/sくらい？)で割った時間とそこからending pointまで滑走路を駆け抜ける時間の合計
            dist1 = utils.shortest_path_distance(self.coord, self.runway.takeoff_starting_points[0], G) # どのstarting_pointを選ぶかは要検討
            self.standard_stay_time = dist1 / 10 + 25 # 滑走路走行にかかる時間を25秒とした
            return self.standard_stay_time
        else: # 着陸機の場合
            # とりあえず150秒に設定 後で要検討
            self.standard_stay_time = 150
            return self.standard_stay_time

    def add_time_penalty(self, t: float): # time_since_appearanceにtを追加したあとに呼ばれるメソッド
        penalty_per_sec = -1.0 / 1000 # standard stay time から30分過ぎた時の累積報酬が離着陸完了の報酬と等しくなるように
        if self.time_since_appearance - t >= self.standard_stay_time:
            self.reward_per_timestep += t * penalty_per_sec
        elif self.time_since_appearance - t < self.standard_stay_time and self.time_since_appearance > self.standard_stay_time:
            self.reward_per_timestep += (self.time_since_appearance - self.standard_stay_time) * penalty_per_sec

    def add_time_penalty2(self, t: float): # ルート固定用のバージョン
        penalty_per_sec = -0.004
        self.reward_per_timestep += t * penalty_per_sec

class Airport:
    def __init__(self, G):
        self.graph = G
        self.planes: list[Aircraft] = [] # 登録されている機体のリスト
        self.spots: list[Spot] = [] # 登録されているスポットのリスト
        self.runways: list[Runway] = [] # 使える滑走路のリスト


    # JSONファイルからスポット情報を取り込んでスポットオブジェクトを生成し、self.spotsに追加するメソッド
    def set_spots(self, file_path: str):
        """
        JSONファイルからスポット情報を取り込んでスポットオブジェクトを生成し、self.spotsに追加するメソッド
        """
        with open(file_path, "r") as f:
            spots_info = json.load(f)

        self.spots.clear() # まずスポットリストを空配列に

        for info in spots_info["spots"]:
            node_id = osmnx.nearest_nodes(self.graph, info["x"], info["y"])
            if info["include"]:
                spot = Spot((self.graph.nodes[node_id]["x"], self.graph.nodes[node_id]["y"]), node_id, arr=info["arr"], dep=info["dep"], comment=info["_comment"])
                self.spots.append(spot)


    # JSONファイルから滑走路情報を取り込んでランウェイオブジェクトを生成しrunwaysリストに追加するメソッド
    def set_runways(self, file_path: str):
        """
        JSONファイルから滑走路情報を取り込んでランウェイオブジェクトを生成し、self.runwaysに追加するメソッド
        """
        with open(file_path, "r") as f:
            runways = json.load(f)["runways"]

        for runway_info in runways:
            runway = Runway()

            runway.id = runway_info["id"]
            runway.road_id = runway_info["road_id"]

            # jsonの座標は全てlatlonで記載されていることに注意
            runway.entry_point = runway_info["entry_point"]
            runway.entry_threshold = runway_info["entry_threshold"]
            runway.approaching_points = runway_info["approaching_points"]
            runway.takeoff_starting_points = runway_info["takeoff_starting_points"]
            runway.exit_point = runway_info["exit_point"]

            runway.approaching_points_id = copy.deepcopy(runway.approaching_points)
            runway.takeoff_starting_points_id = copy.deepcopy(runway.takeoff_starting_points)

            # 各座標をlatlonからxy座標へ変換
            # 正確な座標を出すためにグラフ上のノードの座標を代入し、各ノードのidもここで記録
            runway.entry_point, runway.entry_point_id = utils.ll_nearest_node(runway.entry_point, self.graph)
            runway.entry_threshold, runway.entry_threshold_id = utils.ll_nearest_node(runway.entry_threshold, self.graph)
            for i, starting_point in enumerate(runway.takeoff_starting_points):
                runway.takeoff_starting_points[i], runway.takeoff_starting_points_id[i] = utils.ll_nearest_node(starting_point, self.graph)
                for j, approaching_point in enumerate(runway.approaching_points[i]):
                    runway.approaching_points[i][j], runway.approaching_points_id[i][j] = utils.ll_nearest_node(approaching_point, self.graph)
            runway.exit_point, runway.exit_point_id = utils.ll_nearest_node(runway.exit_point, self.graph)

            runway.runway_boundary = (utils.llCoord(runway_info["runway_bbox"][0]).xy, utils.llCoord(runway_info["runway_bbox"][1]).xy,
                                      utils.llCoord(runway_info["runway_bbox"][2]).xy, utils.llCoord(runway_info["runway_bbox"][3]).xy)

            self.runways.append(runway)


class Spot:
    def __init__(self, coord_in_latlon: coord_ll, node_id: int, arr = True, dep = True, is_available = True, comment=""):
        self.coord: coord_xy = list(utils.llCoord(coord_in_latlon).xy)
        self.node_id = node_id # Networkxのグラフのnode id
        self.__available_for_arrival = arr # 到着機を収容可能か
        self.__available_for_departure = dep # 出発機を収容可能か
        self.is_available = is_available # スポットが空いていて、かつ機体を収容できるか
        self.become_available_in = 0.0 # is_availableがfalseの場合に、スポットがavailableになるまでの秒数(float)
        self.is_counting_down = False # become_available_inをタイムステップごとに減らしていくか
        self.occupying_plane: Aircraft | None = None # どの機体によってスポットが占められているか
        self.comment = comment # デバッグ用


    # スポットに到着/出発機が収容できるかどうかは初期設定時以外は変更不可にする意図
    @property
    def is_available_for_arrival(self):
        return self.__available_for_arrival

    @property
    def is_available_for_departure(self):
        return self.__available_for_departure


class Runway:
    def __init__(self):
        self.id: int | None = None
        self.road_id: int | None = None

        self.entry_point: coord_xy = []
        self.entry_threshold: coord_xy = []
        self.approaching_points: list[list[coord_xy]] = []
        self.takeoff_starting_points: list[coord_xy] = []
        self.exit_point: coord_xy = []
        self.runway_boundary: tuple[coord_xy, coord_xy, coord_xy, coord_xy] = ()

        self.entry_point_id: int | None = None
        self.entry_threshold_id: int | None = None
        self.approaching_points_id: list[list[int]] = []
        self.takeoff_starting_points_id: list[int] = []
        self.exit_point_id: int | None = None

        self.occupied_by: list[Aircraft] = [] # runway_boundary内にいる機体のリスト


class Env:
    def __init__(self, airport: Airport, fixed_n_aircraft: int | None = None):
        self.airport = airport
        self.timestep: float = 1.0 # 秒。
        self.n_of_aircraft = fixed_n_aircraft # この環境が取り扱う機体数

        # 機体数が固定なら__init__()で機体をdeployしてしまう
        if fixed_n_aircraft is not None:
            self.airport.planes = [None] * fixed_n_aircraft
            """ for i in range(fixed_n_aircraft):
                self.deploy_dep_plane() """


    def __move_and_rotate(self, plane: Aircraft, t: float, v0: float = 10.0, a: float = 0.0):
        """
        機体の移動と回転を処理するメソッド
        """
        # acceleration: float = a
        velocity: float = v0 # 10メートル毎秒 一旦固定でおいておく

        dist_to_travel = utils.distance_between(plane.next_coords[0], plane.coord)
        # dist_traveled = velocity * self.timestep # 等加速度つけた場合は(2*V_old+a*timestep)*timestep/2
        dist_traveled = (2*velocity + a*self.timestep) * self.timestep / 2

        for i in range(len(plane.next_coords)):
            if i == 0:
                if dist_traveled < dist_to_travel: # (1)
                    old_coord = list(plane.coord)
                    plane.coord[0] += dist_traveled * (plane.next_coords[0][0] - plane.coord[0]) / dist_to_travel
                    plane.coord[1] += dist_traveled * (plane.next_coords[0][1] - plane.coord[1]) / dist_to_travel

                    match plane.mode:
                        case Mode.PUSHBACK | Mode.PUSHBACK_READY:
                            plane.u = old_coord
                            plane.v = list(plane.coord)
                        case Mode.TAXI | Mode.TAKEOFF | Mode.LANDING:
                            plane.u = list(plane.coord)
                            plane.v = old_coord
                        case _:
                            pass

                    break
                elif len(plane.next_coords) == 1: # (2), (3)
                    old_coord = list(plane.coord)
                    plane.coord[0], plane.coord[1] = plane.next_coords[0]

                    match plane.mode:
                        case Mode.PUSHBACK | Mode.PUSHBACK_READY:
                            plane.u = old_coord
                            plane.v = list(plane.coord)
                        case Mode.TAXI | Mode.TAKEOFF | Mode.LANDING:
                            plane.u = list(plane.coord)
                            plane.v = old_coord
                        case _:
                            pass

                    plane.next_coords.clear()
                    break
            else:
                tmp = dist_to_travel
                dist_to_travel += utils.distance_between(plane.next_coords[i], plane.next_coords[i-1])

                if dist_traveled < dist_to_travel: # (5), (6)?
                    old_coord = list(plane.coord)

                    dist_from_prev_point = dist_traveled - tmp
                    dist_between_points = utils.distance_between(plane.next_coords[i], plane.next_coords[i-1])
                    plane.coord[0] = plane.next_coords[i-1][0] + dist_from_prev_point * (plane.next_coords[i][0] - plane.next_coords[i-1][0]) / dist_between_points
                    plane.coord[1] = plane.next_coords[i-1][1] + dist_from_prev_point * (plane.next_coords[i][1] - plane.next_coords[i-1][1]) / dist_between_points

                    match plane.mode:
                        case Mode.PUSHBACK | Mode.PUSHBACK_READY:
                            plane.u = list(plane.next_coords[i-1])
                            plane.v = list(plane.coord)
                        case Mode.TAXI | Mode.TAKEOFF | Mode.LANDING:
                            plane.u = list(plane.coord)
                            plane.v = list(plane.next_coords[i-1])
                        case _:
                            pass

                    del plane.next_coords[:i]
                    break
                elif i == len(plane.next_coords) - 1: # (4)
                    plane.coord[0], plane.coord[1] = plane.next_coords[-1]

                    match plane.mode:
                        case Mode.PUSHBACK | Mode.PUSHBACK_READY:
                            plane.u = list(plane.next_coords[-2])
                            plane.v = list(plane.coord)
                        case Mode.TAXI | Mode.TAKEOFF | Mode.LANDING:
                            plane.u = list(plane.coord)
                            plane.v = list(plane.next_coords[-2])
                        case _:
                            pass

                    plane.next_coords.clear()
                    break

        # uとvから機体の角度を算出する処理
        plane.rotation = utils.uv_to_rot(plane.u, plane.v)

        plane.velocity = velocity



    def __next_step(self, plane: Aircraft, t: float): # のちのちvとaも引数として受け入れる
        """
        機体の次のステップを計算するメソッド
        """
        velocity: float = 10.0 # 10m/s = 36km/h 一旦固定でおいておく 後で要変更

        match plane.mode:
            case Mode.PUSHBACK_READY:
                plane.time_since_appearance += t
                # reward_per_planeの設定
                plane.add_time_penalty(t)
            case Mode.PUSHBACK:
                velocity = 3.0 # プッシュバック時は 3m/s = 10.8km/h
                if plane.next_coords: # next_coordsから、トーイングカー取り外しモードへの移行がこのタイムステップで起き得るかどうかを判定する
                    rots = []
                    rots.append(plane.rotation) # rot[0]
                    rots.append(utils.uv_to_rot(plane.coord, plane.next_coords[0])) # rot[1]

                    # rot[2]以降のセット
                    for i in range(1, len(plane.next_coords)): # もし len(coords) == 1 ならこのfor文は何もしない
                        rots.append(utils.uv_to_rot(plane.next_coords[i-1], plane.next_coords[i]))

                    for i in range(len(rots) - 1): # 切り替わりがあって、そのポイントまで到達するかどうか。
                        if utils.degree_diff(rots[i], rots[i+1]) > Aircraft.allowed_rot_pb: # coord[i-1]で切り替わり(interpret()で見てるのでi==0でこの条件を満たすことはないはず)
                            d = utils.total_distance_from_coords([plane.coord] + plane.next_coords[:i])
                            if velocity * t > d: # 到達するなら、モードを取り外し中に変更する
                                t_mode = d / velocity
                                t_remaining = t - t_mode
                                if i > 1:
                                    plane.u = plane.next_coords[i-2]
                                    plane.v = plane.next_coords[i-1]
                                elif i == 1:
                                    plane.u = plane.coord
                                    plane.v = plane.next_coords[i-1]
                                plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                                plane.coord = plane.next_coords[i-1]
                                del plane.next_coords[:i]
                                plane.mode = Mode.RELEASE_PUSHBACK
                                plane.time_since_appearance += t_mode
                                plane.add_time_penalty(t_mode)
                                self.__next_step(plane, t_remaining)
                                return # これあってる？

                if plane.next_coords:
                    self.__move_and_rotate(plane, t, v0=velocity)
                plane.time_since_appearance += t
                # reward_per_planeの設定
                plane.add_time_penalty(t)
            case Mode.RELEASE_PUSHBACK:
                if plane.tow_car_removal_remaining_time > t: # トーイングカー取り外しが終わらない場合
                    plane.tow_car_removal_remaining_time -= t
                    plane.time_since_appearance += t
                    # reward_per_planeの設定
                    plane.add_time_penalty(t)
                else: # トーイングカー取り外しが終わる場合
                    plane.mode = Mode.TAXI
                    plane.time_since_appearance += plane.tow_car_removal_remaining_time
                    # reward_per_planeの設定
                    plane.add_time_penalty(plane.tow_car_removal_remaining_time)
                    plane.tow_car_removal_remaining_time = 0.0
                    self.__next_step(plane, t - plane.tow_car_removal_remaining_time)
            case Mode.TAXI:
                # まずこのタイムステップでmodeがTAKEOFFになるかどうかを判定
                # next_coordsに離陸のポイントが含まれるか
                for i, coord in enumerate(plane.next_coords): # next_coordsが空ならこのfor文は実行されない
                    for starting_point in plane.runway.takeoff_starting_points:

                        # next_coordの座標がstarting_pointの座標と同じかどうか
                        if math.isclose(coord[0], starting_point[0]) and math.isclose(coord[1], starting_point[1]): # starting_point[1]以降もみないとダメ
                            # やっぱこの行でstarting_pointにtで到達できるかの判定をしたほうがいいかも そのほうが効率的。
                            dist_to_starting_point = utils.total_distance_from_coords([plane.coord] + plane.next_coords[:i+1])
                            #print(dist_to_starting_point)
                            if velocity * t >= dist_to_starting_point:
                                print("くか")
                                if i >= 1:
                                    print("くか1")
                                    for approaching_point in plane.runway.approaching_points[0]: # starting_point[1]以降も見るなら要変更
                                        # approaching_point_xy = utils.llCoord(approaching_point).xy
                                        if math.isclose(plane.next_coords[i-1][0], approaching_point[0]) and math.isclose(plane.next_coords[i-1][1], approaching_point[1]):
                                            print("くか3")
                                            plane.coord = list(starting_point)
                                            plane.u = list(starting_point)
                                            plane.v = list(approaching_point)
                                            plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                                            plane.velocity = velocity
                                            plane.mode = Mode.TAKEOFF
                                            # next_coordsをこの行で設定
                                            plane.next_coords = [plane.runway.exit_point]
                                            t_mode = dist_to_starting_point / velocity # t_mode は後で計算法を変更する予定
                                            t_remaining = t - t_mode
                                            plane.time_since_appearance += t_mode
                                            print(plane.coord)
                                            print(plane.next_coords)
                                            plane.add_time_penalty(t_mode)
                                            self.__next_step(plane, t_remaining)
                                            return # あってる？
                                else:
                                    print("くか2")
                                    current_coord = utils.xyCoord(plane.coord)

                                    #自分が今いるエッジの端点(u, v)を取得
                                    u, v, _ = osmnx.nearest_edges(self.airport.graph, current_coord.latlon[0], current_coord.latlon[1])
                                    u_coord_xy = utils.llCoord((self.airport.graph.nodes[u]["x"], self.airport.graph.nodes[u]["y"])).xy
                                    v_coord_xy = utils.llCoord((self.airport.graph.nodes[v]["x"], self.airport.graph.nodes[v]["y"])).xy

                                    for approaching_point in plane.runway.approaching_points[0]: # starting_point[1]以降も見るなら要変更
                                        # approaching_point_xy = utils.llCoord(approaching_point).xy
                                        if (math.isclose(u_coord_xy[0], approaching_point[0]) and math.isclose(u_coord_xy[1], approaching_point[1]))\
                                            or (math.isclose(v_coord_xy[0], approaching_point[0]) and math.isclose(v_coord_xy[1], approaching_point[1])):
                                            plane.coord = list(starting_point)
                                            plane.u = list(starting_point)
                                            plane.v = list(approaching_point)
                                            plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                                            plane.velocity = velocity
                                            plane.mode = Mode.TAKEOFF
                                            # next_coordsをこの行で設定
                                            plane.next_coords = [plane.runway.exit_point]
                                            t_mode = dist_to_starting_point / velocity # t_mode は後で計算法を変更する予定
                                            t_remaining = t - t_mode
                                            plane.time_since_appearance += t_mode
                                            plane.add_time_penalty(t_mode)
                                            self.__next_step(plane, t_remaining)
                                            return # あってる？

                # ここまで到達するということはこのタイムステップではmodeはTAKEOFFに移行しないということ
                if plane.next_coords:
                    self.__move_and_rotate(plane, t)
                plane.time_since_appearance += t
                plane.add_time_penalty(t)

            case Mode.TAKEOFF:
                # 加速度2[m/s^2]ぐらいでmoveしていこう。静止状態から2kmで250km/hぐらいまで加速する
                # ending_pointまで到達するかどうかを判断。
                a = 2
                traveling_dist = (plane.velocity * t) + (a * t**2 / 2) # plane.velocityは事前に設定しとけよ
                remaining_dist = utils.distance_between(plane.coord, plane.runway.exit_point)

                if traveling_dist > remaining_dist: # 消失ポイントまで到達した場合
                    plane.coord = list(plane.runway.exit_point)
                    t_mode = (-plane.velocity + math.sqrt(plane.velocity**2 + 2*a*remaining_dist)) / a
                    plane.time_since_appearance += t_mode
                    plane.add_time_penalty(t_mode)
                    plane.reward_per_timestep += 10.0 - 2*(1-math.exp(-plane.time_since_appearance/100)) # 離陸に成功したので報酬 (額は要検証)
                    print("離陸したああああああああああああああああああああああああああ")
                    if self.n_of_aircraft is not None:
                        self.airport.planes[self.airport.planes.index(plane)] = None
                    else:
                        plane.unregister(self.airport)
                else:
                    self.__move_and_rotate(plane, t, v0=plane.velocity, a=a)
                    plane.velocity += a * t
                    plane.time_since_appearance += t
                    plane.add_time_penalty(t)
            case Mode.LANDING:
                pass



    def step(self, end_ep=False):
        """
        環境の1ステップを進めるメソッド
        """
        reward = 0.0
        state = []
        for plane in self.airport.planes:
            self.__next_step(plane, self.timestep)
            if not plane.reward1:
                if utils.distance_between(utils.llCoord((130.4444346, 33.5973855)).xy, plane.coord) < 10.3:
                    if 100 < plane.rotation < 270:
                        plane.reward_per_timestep += 1.0
                        plane.reward1 = True
                        print("reward1 A!!!!!")
                elif utils.distance_between(utils.llCoord((130.4436123, 33.5981716)).xy, plane.coord) < 20:
                    if 180 < plane.rotation < 270:
                        plane.reward_per_timestep += 1.0
                        plane.reward1 = True
                        print("reward1 B!!!!!")
                elif utils.distance_between(utils.llCoord((130.4438384, 33.5988749)).xy, plane.coord) < 12:
                    if 180 < plane.rotation < 270:
                        plane.reward_per_timestep += 1.0
                        plane.reward1 = True
                        print("reward1 C!!!!!")
            if not plane.reward2:
                if utils.distance_between(utils.llCoord((130.4435379, 33.5968249)).xy, plane.coord) < 10:
                    if 170 < plane.rotation < 270:
                        plane.reward_per_timestep += 1.0
                        plane.reward2 = True
                        print("reward2 A!!!!!")
                elif utils.distance_between(utils.llCoord((130.4432805, 33.597059)).xy, plane.coord) < 10:
                    if 180 < plane.rotation < 300:
                        plane.reward_per_timestep += 1.0
                        plane.reward2 = True
                        print("reward2 B!!!!!")

            reward += plane.reward_per_timestep
            plane.reward_per_timestep = 0.0

        # 使えないスポットのカウントダウンを進める処理
        for spot in self.airport.spots:
            if (not spot.is_available) and spot.is_counting_down:
                spot.become_available_in -= self.timestep
                if spot.become_available_in < 0.0: # 規定時間が過ぎたらスポットを使えるようにする
                    spot.become_available_in = 0.0
                    spot.is_available = True
                    spot.is_counting_down = False


        # 離着陸機をdeployする処理
        if self.n_of_aircraft is not None:
            n_planes: int = 0
            for plane_slot in self.airport.planes:
                if plane_slot is not None: n_planes += 1
            if n_planes < self.n_of_aircraft: # 常にn機の状態を保つための処理
                for i in range(self.n_of_aircraft - n_planes):
                    self.deploy_dep_plane()
                    # もしくはself.deploy_arr_plane()
        else:
            pass # ランダムに離着陸機体をdeployする処理

        # 衝突を判定してrewardに足す処理. (ゲームリセットもする？)
        if len(self.airport.planes) >= 2:
            plane_combinations = itertools.combinations(self.airport.planes, 2)
            for comb in plane_combinations:
                if comb[0] is not None and comb[1] is not None:
                    if utils.distance_between(comb[0].coord, comb[1].coord) < 30: # 2機の距離が30m未満なら衝突と判断
                        reward -= 0.03 # この報酬の値は要検証
                        end_ep = True


        for plane in self.airport.planes:
            rlcoord = utils.RL_Coord.to_rl_coord(plane.coord)
            rldestcoord = utils.RL_Coord.to_rl_coord(plane.dest_coord)
            state += [rlcoord[0], rlcoord[1], plane.velocity, math.sin(math.radians(plane.rotation)), math.cos(math.radians(plane.rotation)), rldestcoord[0], rldestcoord[1], plane.time_since_appearance/3600, *Mode.to_onehot_vec(plane.mode)]

        if end_ep: return state, reward, True
        else: return state, reward, False


    def interpret_actions(self, targets: tuple[coord_xy, ...] | list[coord_xy]): # 複数機に対する指示を受け付ける。将来的には加速度の変化も受け付けたい

        for i, target in enumerate(targets): # targetを点p0とする
            match self.airport.planes[i].mode:
                case Mode.TAKEOFF | Mode.LANDING:
                    continue # self.airport.planes[i]のモードがTAKEOFFかLANDINGなら指示を無視するからこれ以下の処理はいらない

            target_latlon = utils.xyCoord(target).latlon
            # print(target_latlon)
            # 新しい点を指定して、最も近いエッジ上の点を探す
            a = osmnx.nearest_edges(self.airport.graph, target_latlon[0], target_latlon[1]) # aには(u, v, key)のtupleが入る
            p1 = utils.llCoord([self.airport.graph.nodes[a[0]]["x"], self.airport.graph.nodes[a[0]]["y"]])
            p2 = utils.llCoord([self.airport.graph.nodes[a[1]]["x"], self.airport.graph.nodes[a[1]]["y"]])

            # ベクトルAはp2-p1, ベクトルBはp0-p1
            vec_A = [p2.xy[0] - p1.xy[0], p2.xy[1] - p1.xy[1]]
            vec_B = [target[0] - p1.xy[0], target[1] - p1.xy[1]]

            # t: ベクトルBのベクトルAに対する射影 t=(A・B)/|A|^2
            t = (vec_A[0] * vec_B[0] + vec_A[1] * vec_B[1]) / (vec_A[0]**2 + vec_A[1]**2)
            # assert 0 <= t and t <= 1, "t is not within the range 0 <= t <= 1"

            # ターゲットに最も近いエッジ上の点をcoord_xyで表す
            if 0 <= t and t <= 1:
                p_target: coord_xy = [p1.xy[0] + (p2.xy[0] - p1.xy[0]) * t, p1.xy[1] + (p2.xy[1] - p1.xy[1]) * t]
            elif t < 0:
                p_target: coord_xy = [p1.xy[0], p1.xy[1]]
            elif t > 1:
                p_target: coord_xy = [p2.xy[0], p2.xy[1]]

            plane_coord = utils.xyCoord(self.airport.planes[i].coord)

            if self.airport.planes[i].mode == Mode.PUSHBACK_READY: # プッシュバック前はスポットノードからのルートだけ見ればよい
                spot_node = osmnx.nearest_nodes(self.airport.graph, plane_coord.latlon[0], plane_coord.latlon[1])

                if spot_node == a[0] or spot_node == a[1]: # スポットがあるエッジとターゲットのエッジが一致する場合
                    candidate = [p_target] if self.__is_valid_coords(self.airport.planes[i], [p_target]) else None
                else:
                    route_A = osmnx.shortest_path(self.airport.graph, spot_node, a[0], cpus=None)
                    route_B = osmnx.shortest_path(self.airport.graph, spot_node, a[1], cpus=None)

                    # nodeのidのリストをcoord_xyのリストに変換
                    for k, id in enumerate(route_A):
                        route_A[k] = utils.llCoord([self.airport.graph.nodes[id]["x"], self.airport.graph.nodes[id]["y"]]).xy
                    for k, id in enumerate(route_B):
                        route_B[k] = utils.llCoord([self.airport.graph.nodes[id]["x"], self.airport.graph.nodes[id]["y"]]).xy

                    dist_route_A = utils.total_distance_from_coords(route_A)
                    dist_route_A += utils.distance_between(utils.llCoord([self.airport.graph.nodes[a[0]]["x"], self.airport.graph.nodes[a[0]]["y"]]).xy, p_target)
                    dist_route_B = utils.total_distance_from_coords(route_B)
                    dist_route_B += utils.distance_between(utils.llCoord([self.airport.graph.nodes[a[1]]["x"], self.airport.graph.nodes[a[1]]["y"]]).xy, p_target)

                    if dist_route_A <= dist_route_B:
                        route_A.pop(0)
                        candidate = route_A + [p_target] # listに対する+演算子は新たなオブジェクトを生成する
                    else:
                        route_B.pop(0)
                        candidate = route_B + [p_target]

                    if not self.__is_valid_coords(self.airport.planes[i], candidate):
                        candidate = None
            else:
                # 機体の現在位置からtargetまでのルート
                # 基本2点間にいるはずなので、その2点それぞれからのtargetまでのルートの内、総距離が短い方を選択
                # ではなく、2点それぞれからのtargetまでのルートの内、validな方を選択
                edge = osmnx.nearest_edges(self.airport.graph, plane_coord.latlon[0], plane_coord.latlon[1])

                if (edge[0] == a[0] and edge[1] == a[1]) or (edge[1] == a[0] and edge[0] == a[1]): # 機体がいるエッジとターゲットのエッジが一致する場合
                    candidate = [p_target] if self.__is_valid_coords(self.airport.planes[i], [p_target]) else None
                else:
                    candidate_l: list[list[coord_xy]] = [None, None]
                    for j in range(2): # edge[0]とedge[1]に対しての操作
                        route_A = osmnx.shortest_path(self.airport.graph, edge[j], a[0], cpus=None)
                        route_B = osmnx.shortest_path(self.airport.graph, edge[j], a[1], cpus=None)

                        # nodeのidのリストをcoord_xyのリストに変換
                        for k, id in enumerate(route_A):
                            route_A[k] = utils.llCoord([self.airport.graph.nodes[id]["x"], self.airport.graph.nodes[id]["y"]]).xy
                        for k, id in enumerate(route_B):
                            route_B[k] = utils.llCoord([self.airport.graph.nodes[id]["x"], self.airport.graph.nodes[id]["y"]]).xy

                        if len(route_A) > 1: dist_route_A = utils.total_distance_from_coords(route_A)
                        else: dist_route_A = 0.0
                        dist_route_A += utils.distance_between(utils.llCoord([self.airport.graph.nodes[a[0]]["x"], self.airport.graph.nodes[a[0]]["y"]]).xy, p_target)
                        dist_route_A += utils.distance_between(utils.llCoord([self.airport.graph.nodes[edge[j]]["x"], self.airport.graph.nodes[edge[j]]["y"]]).xy, plane_coord.xy)

                        if len(route_B) > 1:dist_route_B = utils.total_distance_from_coords(route_B)
                        else: dist_route_B = 0.0
                        dist_route_B += utils.distance_between(utils.llCoord([self.airport.graph.nodes[a[1]]["x"], self.airport.graph.nodes[a[1]]["y"]]).xy, p_target)
                        dist_route_B += utils.distance_between(utils.llCoord([self.airport.graph.nodes[edge[j]]["x"], self.airport.graph.nodes[edge[j]]["y"]]).xy, plane_coord.xy)

                        if dist_route_A <= dist_route_B:
                            candidate_l[j] = route_A + [p_target] # listに対する+演算子は新たなオブジェクトを生成する
                        else:
                            candidate_l[j] = route_B + [p_target]

                    # デバッグ用
                    """ latloncd = [None, None]
                    latloncd[0] = [utils.xyCoord(coord).latlon for coord in candidate_l[0]]
                    latloncd[1] = [utils.xyCoord(coord).latlon for coord in candidate_l[1]]
                    print(latloncd[0])
                    print("---------")
                    print(latloncd[1]) """
                    # デバッグ用ここまで

                    if self.__is_valid_coords(self.airport.planes[i], candidate_l[0]):
                        candidate = candidate_l[0]
                    elif self.__is_valid_coords(self.airport.planes[i], candidate_l[1]):
                        candidate = candidate_l[1]
                    else:
                        candidate = None


            match self.airport.planes[i].mode:
                case Mode.PUSHBACK_READY:
                    if candidate is not None: # next_coordsがvalidならモードをPUSHBACKにし、スポットのタイマーをセットする
                        self.airport.planes[i].mode = Mode.PUSHBACK
                        self.airport.planes[i].spot.is_counting_down = True
                        self.airport.planes[i].spot.become_available_in = 180
                        self.airport.planes[i].next_coords = list(candidate)
                case Mode.PUSHBACK:
                    if candidate is None:
                        #self.airport.planes[i].next_coords = []
                        pass
                    else:
                        if utils.degree_diff(self.airport.planes[i].rotation, utils.uv_to_rot(self.airport.planes[i].coord, candidate[0])) > Aircraft.allowed_rot_pb:
                            self.airport.planes[i].mode = Mode.RELEASE_PUSHBACK
                            self.airport.planes[i].next_coords = list(candidate) # あんま意味ないけど一応
                        else:
                            # next_step()で切り替わりまで到達するならその機体のmodeがRELEASE_PUSHBACKになる
                            self.airport.planes[i].next_coords = list(candidate)
                case Mode.RELEASE_PUSHBACK:
                    if candidate is None:
                        #self.airport.planes[i].next_coords = []
                        pass
                    else:
                        self.airport.planes[i].next_coords = list(candidate)
                case Mode.TAXI:
                    if candidate is None:
                        #self.airport.planes[i].next_coords = []
                        pass
                    else:
                        self.airport.planes[i].next_coords = list(candidate)
                case Mode.TAKEOFF:
                    pass
                case Mode.LANDING:
                    pass


    def __is_valid_coords(self, plane: Aircraft, coords: tuple[coord_xy, ...] | list[coord_xy]) -> bool:
        assert coords, "Error: Length of \"coords\" is zero."

        match plane.mode:
            case Mode.PUSHBACK_READY | Mode.PUSHBACK:
                rots = []
                rots.append(plane.rotation) # rot[0]
                rots.append(utils.uv_to_rot(plane.coord, coords[0])) # rot[1]

                # rot[2]以降のセット
                for i in range(1, len(coords)): # もし len(coords) == 1 ならこのfor文は何もしない
                    rots.append(utils.uv_to_rot(coords[i-1], coords[i]))

                for i in range(len(rots) - 1):
                    if utils.degree_diff(rots[i], rots[i+1]) > Aircraft.allowed_rot_pb:
                        if i + 1 != len(rots) - 1:
                            for j in range(i+1, len(rots)):
                                rots[j] = (rots[j] + 180) % 360 # rots[i+1]以降をuv_to_rot(coords[i], coords[i-1])に変換する操作

                            for k in range(i+1, len(rots)-1):
                                if utils.degree_diff(rots[k], rots[k+1]) > Aircraft.allowed_rot_taxi:
                                    return False

                return True


            case Mode.RELEASE_PUSHBACK | Mode.TAXI:
                rots = []
                rots.append(plane.rotation) # rot[0]
                rots.append(utils.uv_to_rot(coords[0], plane.coord)) # rot[1]

                # rot[2]以降のセット
                for i in range(1, len(coords)): # もし len(coords) == 1 ならこのfor文は何もしない
                    rots.append(utils.uv_to_rot(coords[i], coords[i-1]))

                for i in range(len(rots)-1):
                    if utils.degree_diff(rots[i], rots[i+1]) > Aircraft.allowed_rot_taxi:
                        return False

                return True


    def step2(self, l_theta, l_accel, end_ep=False):
        reward = 0.0
        for i, plane in enumerate(self.airport.planes):
            t = self.timestep
            if plane.mode == Mode.TAXI and plane.is_dead_end:
                plane.time_since_appearance += t
                plane.add_time_penalty(t)
                plane.reward_per_timestep -= 0.005

                plane.reward_per_timestep += 1 / (utils.distance_between(plane.runway.takeoff_starting_points[0], plane.coord)*0.1+10)
                reward += plane.reward_per_timestep
                plane.reward_per_timestep = 0.0
                continue
            d = plane.velocity*t + 0.5*l_accel[i]*t**2

            if plane.mode == Mode.PUSHBACK_READY:
                # もしプッシュバック可能範囲にl_theta[i]があればプッシュバックに移行
                if -180 <= l_theta[i] <= -180+Aircraft.allowed_rot_pb or 180-Aircraft.allowed_rot_pb <= l_theta[i] <= 180:
                    plane.mode = Mode.PUSHBACK
                    plane.spot.is_counting_down = True
                    plane.spot.become_available_in = 180
                    plane.velocity = Aircraft.velocity_pb
                    # time_since_appearanceの更新はplane.mode == Mode.PUSHBACKのブロックで行うのでここではしない
                # そうでなければプッシュバック待ちのまま
                else:
                    plane.time_since_appearance += t
                    plane.add_time_penalty(t)

            if plane.mode == Mode.PUSHBACK:
                # l_theta[i]がプッシュバック継続範囲内にない場合、トーイングカーの取り外しモードへ移行する
                if -Aircraft.allowed_rot_pb < l_theta[i] < Aircraft.allowed_rot_pb:
                    plane.mode = Mode.RELEASE_PUSHBACK
                    plane.velocity = 0.0
                    plane.is_dead_end = False
                    # time_since_appearanceの更新はplane.mode == Mode.RELEASE_PUSHBACKのブロックで行うのでここではしない
                else: # プッシュバックが継続される場合
                    if plane.is_dead_end:
                        plane.time_since_appearance += t
                        plane.add_time_penalty(t)
                        plane.reward_per_timestep -= 0.005

                        plane.reward_per_timestep += 1 / (utils.distance_between(plane.runway.takeoff_starting_points[0], plane.coord)*0.1+10)
                        reward += plane.reward_per_timestep
                        plane.reward_per_timestep = 0.0
                        continue
                    d = plane.velocity*t # プッシュバック時は速度一定
                    d_to_v = utils.distance_between(plane.coord, plane.v)
                    while d >= d_to_v:
                        neighbors = list(self.airport.graph.neighbors(plane.v_id)) # plane.vの隣接ノードのidリスト
                        neighbor_angles = [] # 機首角度からみた相対的な角度のリスト(-180°~180°)
                        for neighbor_id in neighbors:
                            neighbor_coord = utils.node_id_to_coord(neighbor_id, self.airport.graph)
                            v1 = (plane.u[0]-plane.v[0], plane.u[1]-plane.v[1])
                            v2 = (plane.v[0]-neighbor_coord[0], plane.v[1]-neighbor_coord[1])
                            neighbor_angles.append(utils.angle_between(v1, v2))

                        original_index = utils.find_closest_angle_index(l_theta[i], neighbor_angles,
                                                                        [(-Aircraft.allowed_rot_pb, Aircraft.allowed_rot_pb)])

                        #もしneighboranglesの要素がすべて無効だったらplane.is_dead_end = Trueにする
                        if original_index is None:
                            plane.is_dead_end = True
                            plane.coord = list(plane.v)
                            plane.velocity = 0.0
                            plane.time_since_appearance += t
                            plane.add_time_penalty(t)
                            break

                        plane.u_id = plane.v_id
                        plane.v_id = neighbors[original_index]
                        plane.v = utils.node_id_to_coord(plane.v_id, self.airport.graph)
                        plane.u = utils.node_id_to_coord(plane.u_id, self.airport.graph)
                        plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                        plane.coord = list(plane.u)

                        d -= d_to_v
                        d_to_v = utils.distance_between(plane.coord, plane.v)

                    if not plane.is_dead_end:
                        plane.coord[0] += d * (plane.v[0] - plane.coord[0]) / utils.distance_between(plane.coord, plane.v)
                        plane.coord[1] += d * (plane.v[1] - plane.coord[1]) / utils.distance_between(plane.coord, plane.v)
                        plane.time_since_appearance += t
                        plane.add_time_penalty(t)

            if plane.mode == Mode.RELEASE_PUSHBACK:
                assert plane.velocity == 0.0, "plane velocity should be zero when RELEASE_PUSHBACK"
                if plane.tow_car_removal_remaining_time > self.timestep: # トーイングカー取り外しが終わらない場合
                    plane.tow_car_removal_remaining_time -= self.timestep
                    plane.time_since_appearance += self.timestep
                    plane.add_time_penalty(self.timestep)
                else: # トーイングカー取り外しが終わる場合
                    plane.mode = Mode.TAXI
                    plane.time_since_appearance += plane.tow_car_removal_remaining_time
                    plane.add_time_penalty(plane.tow_car_removal_remaining_time)
                    t -= plane.tow_car_removal_remaining_time # tを減らして下のTAXIモードの場合で処理させるように
                    plane.tow_car_removal_remaining_time = 0.0

            if plane.mode == Mode.LANDING:
                t_land = self.timestep
                cos = (plane.runway.exit_point[0] - plane.runway.entry_threshold[0]) / utils.distance_between(plane.runway.exit_point, plane.runway.entry_threshold)
                sin = (plane.runway.exit_point[1] - plane.runway.entry_threshold[1]) / utils.distance_between(plane.runway.exit_point, plane.runway.entry_threshold)
                #print(f"v: {plane.velocity}, t_land: {t_land}, cos: {cos}, sin: {sin}")

                # 着陸機がthresholdをまだ通過してない場合 (減速はしない)
                if plane.next_coords_ids[0] == plane.runway.entry_threshold_id:
                    if plane.velocity*t_land < utils.distance_between(plane.coord, plane.runway.entry_threshold):
                        plane.coord[0] += plane.velocity*t_land * cos
                        plane.coord[1] += plane.velocity*t_land * sin
                    else:
                        t_land -= utils.distance_between(plane.coord, plane.runway.entry_threshold) / plane.velocity
                        plane.coord = list(plane.runway.entry_threshold)
                        plane.u = plane.next_coords[1]
                        plane.v = plane.next_coords[0]
                        plane.u_id = plane.next_coords_ids[1]
                        plane.v_id = plane.next_coords_ids[0]
                        plane.next_coords.pop(0)
                        plane.next_coords_ids.pop(0)

                # 着陸機がthresholdを通過済の場合 (減速をする)
                if not plane.next_coords_ids[0] == plane.runway.entry_threshold_id:
                    # タキシング開始速度まで減速しない場合
                    if plane.velocity-Aircraft.LANDING_DEC*t_land > Aircraft.MAX_V:
                        travel_dist = t_land*(plane.velocity+(plane.velocity-Aircraft.LANDING_DEC*t_land))/2
                        dist = 0.0
                        count = 0
                        while dist < travel_dist:
                            dist += utils.distance_between(plane.coord, plane.next_coords[0]) if count == 0 else utils.distance_between(plane.next_coords[count-1], plane.next_coords[count])
                            count += 1

                        plane.coord[0] += travel_dist * cos
                        plane.coord[1] += travel_dist * sin
                        plane.velocity -= Aircraft.LANDING_DEC*t_land

                        if count > 1:
                            plane.u = plane.next_coords[count-1]
                            plane.v = plane.next_coords[count-2]
                            plane.u_id = plane.next_coords_ids[count-1]
                            plane.v_id = plane.next_coords_ids[count-2]
                            for _ in range(count-1):
                                plane.next_coords.pop(0)
                                plane.next_coords_ids.pop(0)
                    # タキシングが開始できる速度まで減速する場合
                    else:
                        t_bar = (plane.velocity - Aircraft.MAX_V) / Aircraft.LANDING_DEC # 速度をMAX_Vまで落とすのにかかる時間 (t_land >= t_bar)
                        travel_dist = t_bar*(plane.velocity+(plane.velocity-Aircraft.LANDING_DEC*t_bar))/2
                        dist = 0.0
                        count = 0
                        while dist >= travel_dist:
                            dist += utils.distance_between(plane.coord, plane.next_coords[0]) if count == 0 else utils.distance_between(plane.next_coords[count-1], plane.next_coords[count])
                            count += 1

                        plane.coord[0] += travel_dist * cos
                        plane.coord[1] += travel_dist * sin
                        plane.velocity = Aircraft.MAX_V

                        if count > 1:
                            plane.u = plane.next_coords[count-1]
                            plane.v = plane.next_coords[count-2]
                            plane.u_id = plane.next_coords_ids[count-1]
                            plane.v_id = plane.next_coords_ids[count-2]
                            for _ in range(count-1):
                                plane.next_coords.pop(0)
                                plane.next_coords_ids.pop(0)
                        plane.mode = Mode.TAXI
                        t = t_land - t_bar


            if plane.velocity + l_accel[i] * t < 0: # 時間tの間に速さが0になる場合
                d = plane.velocity*(-plane.velocity/l_accel[i]) + 0.5*l_accel[i]*(-plane.velocity/l_accel[i])**2
            elif plane.velocity + l_accel[i] * t > Aircraft.MAX_V: # 時間tの間に速さがタキシングの最大速度を超える場合
                t_vmax = (Aircraft.MAX_V - plane.velocity) / l_accel[i] # MAX_Vになる時間
                d = 0.5 * (plane.velocity + Aircraft.MAX_V) * t_vmax + Aircraft.MAX_V * (t - t_vmax) # (t_vmaxまでに進む距離) + (t_vmaxからtまでに進む距離)
            else: # それ以外
                d = plane.velocity*t + 0.5*l_accel[i]*t**2 # t==self.timestepとは限らないのでdを再計算
            if plane.mode == Mode.TAXI:
                d_to_u = utils.distance_between(plane.coord, plane.u)
                while d >= d_to_u:
                    #もしvがapproaching_pointsのうちの一つかつ、uがstarting_pointsのうちの一つなら
                    ##モードをTAKEOFFにし、vをstarting_pointに、uをending_pointに設定。tをstarting_pointまでの移動にかかった時間だけ減らす
                    ##plane.coordはstarting_pointの座標に設定、plane.velocityはplane.velocity += l_accel[i] * (starting_pointまでの移動にかかった時間)
                    ##time_since_appearanceも更新
                    if plane.is_departure:
                        if plane.u_id in self.airport.runways[0].takeoff_starting_points_id: # 使うrunwayはインデックス番号0と固定していることに注意
                            idx_start = self.airport.runways[0].takeoff_starting_points_id.index(plane.u_id)
                            if plane.v_id in self.airport.runways[0].approaching_points_id[idx_start]:
                                print("ああああああああああああああああああ")
                                d_to_starting_point = utils.distance_between(plane.coord, self.airport.runways[0].takeoff_starting_points[idx_start])
                                t_to_starting_point = (math.sqrt(plane.velocity**2 + 2*l_accel[i]*d_to_starting_point) - plane.velocity) / l_accel[i]

                                plane.mode = Mode.TAKEOFF
                                plane.reward_per_timestep += 1.0
                                plane.v = list(self.airport.runways[0].takeoff_starting_points[idx_start])
                                plane.v_id = self.airport.runways[0].takeoff_starting_points_id[idx_start]
                                plane.u = list(self.airport.runways[0].exit_point)
                                plane.u_id = self.airport.runways[0].exit_point_id
                                plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                                plane.coord = list(self.airport.runways[0].takeoff_starting_points[idx_start])
                                plane.velocity = utils.clip(plane.velocity+l_accel[i]*t_to_starting_point, 0.0, Aircraft.MAX_V)
                                plane.time_since_appearance += t_to_starting_point
                                plane.add_time_penalty(t_to_starting_point)
                                t -= t_to_starting_point
                                break

                    neighbors = list(self.airport.graph.neighbors(plane.u_id)) # plane.uの隣接ノードのidリスト
                    neighbor_angles = [] # 機首角度からみた相対的な角度のリスト(-180°~180°)
                    for neighbor_id in neighbors:
                        neighbor_coord = utils.node_id_to_coord(neighbor_id, self.airport.graph)
                        v1 = (plane.u[0]-plane.v[0], plane.u[1]-plane.v[1])
                        v2 = (neighbor_coord[0]-plane.u[0], neighbor_coord[1]-plane.u[1])
                        neighbor_angles.append(utils.angle_between(v1, v2))

                    original_index = utils.find_closest_angle_index(l_theta[i], neighbor_angles, [(-Aircraft.allowed_rot_taxi,0), (0,Aircraft.allowed_rot_taxi)])

                    #もしneighboranglesの要素がすべて無効だったらplane.is_dead_end = Trueにする
                    ##そしてplane.coord = list(plane.u)としてからbreak
                    if original_index is None:
                        plane.is_dead_end = True
                        plane.coord = list(plane.u)
                        plane.velocity = 0.0
                        plane.time_since_appearance += t
                        plane.add_time_penalty(t)

                        # 到着機がスポットに入ったので報酬を与える処理など
                        if (not plane.is_departure) and utils.distance_between(plane.dest_coord, plane.coord) < 1.0:
                            plane.spot.is_available = True
                            plane.reward_per_timestep += 1.0
                            if self.n_of_aircraft is not None:
                                self.airport.planes[self.airport.planes.index(plane)] = None
                            else:
                                plane.unregister(self.airport)
                        break

                    plane.v_id = plane.u_id
                    plane.u_id = neighbors[original_index]
                    plane.v = utils.node_id_to_coord(plane.v_id, self.airport.graph)
                    plane.u = utils.node_id_to_coord(plane.u_id, self.airport.graph)
                    plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                    plane.coord = list(plane.v)

                    d -= d_to_u
                    t_to_u = (math.sqrt(plane.velocity**2 + 2*l_accel[i]*d_to_u) - plane.velocity) / l_accel[i]
                    t -= t_to_u
                    plane.velocity = utils.clip(plane.velocity+l_accel[i]*t_to_u, 0.0, Aircraft.MAX_V)
                    plane.time_since_appearance += t_to_u # whileループ内で時間追加しとかないとTAKEOFFに移行した場合にこまる
                    plane.add_time_penalty(t_to_u)
                    d_to_u = utils.distance_between(plane.coord, plane.u)


                if plane.mode == Mode.TAXI and not plane.is_dead_end: # モードがTAKEOFFに移行していれば以下の処理達はスキップされる
                    plane.coord[0] += d * (plane.u[0] - plane.coord[0]) / utils.distance_between(plane.coord, plane.u)
                    plane.coord[1] += d * (plane.u[1] - plane.coord[1]) / utils.distance_between(plane.coord, plane.u)
                    plane.velocity = utils.clip(plane.velocity+l_accel[i]*t, 0.0, Aircraft.MAX_V)
                    plane.time_since_appearance += t
                    plane.add_time_penalty(t)

            if plane.mode == Mode.TAKEOFF:
                # 加速度2[m/s^2]ぐらいでmoveしていこう。静止状態から2kmで250km/hぐらいまで加速する
                a = 2
                traveling_dist = plane.velocity*t + 0.5*a*t**2
                remaining_dist = utils.distance_between(plane.coord, plane.runway.exit_point)

                if traveling_dist >= remaining_dist: # 消失ポイントまで到達した場合
                    print("debug1")
                    plane.coord = list(plane.runway.exit_point)
                    t_mode = (-plane.velocity + math.sqrt(plane.velocity**2 + 2*a*remaining_dist)) / a
                    plane.time_since_appearance += t_mode
                    plane.add_time_penalty(t_mode)
                    if self.n_of_aircraft is not None:
                        self.airport.planes[self.airport.planes.index(plane)] = None
                    else:
                        plane.unregister(self.airport)
                else: # 消失ポイントまで届かない場合
                    plane.coord[0] += traveling_dist * (plane.u[0] - plane.coord[0]) / utils.distance_between(plane.coord, plane.u)
                    plane.coord[1] += traveling_dist * (plane.u[1] - plane.coord[1]) / utils.distance_between(plane.coord, plane.u)
                    plane.velocity += a * t
                    plane.time_since_appearance += t
                    plane.add_time_penalty(t)
            if plane.mode == Mode.TAKEOFF:
                plane.reward_per_timestep += 0.1
            else:
                plane.reward_per_timestep += 1 / (utils.distance_between(plane.runway.takeoff_starting_points[0], plane.coord)*0.1 + 10)
            reward += plane.reward_per_timestep
            plane.reward_per_timestep = 0.0

        # 離陸機が収容されていた(いる)ことにより使えないスポットのカウントダウンを進める処理
        for spot in self.airport.spots:
            if (not spot.is_available) and spot.is_counting_down:
                spot.become_available_in -= self.timestep
                if spot.become_available_in < 0.0: # 規定時間が過ぎたらスポットを使えるようにする
                    spot.become_available_in = 0.0
                    spot.is_available = True
                    spot.is_counting_down = False

        # 離着陸機をdeployする処理
        if self.n_of_aircraft is not None:
            n_planes: int = 0
            for plane_slot in self.airport.planes:
                if plane_slot is not None: n_planes += 1
            if n_planes < self.n_of_aircraft: # 常にn機の状態を保つための処理
                for i in range(self.n_of_aircraft - n_planes):
                    self.deploy_dep_plane()
                    # もしくはself.deploy_arr_plane()
        else:
            pass # ランダムに離着陸機体をdeployする処理

        # 衝突を判定してrewardに足す処理 (ゲームリセットもする？)
        if len(self.airport.planes) >= 2:
            plane_combinations = itertools.combinations(self.airport.planes, 2)
            for comb in plane_combinations:
                if comb[0] is not None and comb[1] is not None:
                    if utils.distance_between(comb[0].coord, comb[1].coord) < 30: # 2機の距離が30m未満なら衝突と判断
                        reward -= 0.05 # この報酬の値は要検証
                        end_ep = True

        return self.get_current_state(), reward, end_ep



    def fixed_route_step(self, l_accel, end_ep=False):
        reward = 0.0
        for i, plane in enumerate(self.airport.planes):
            if plane.mode == Mode.DONE:
                reward += plane.reward_per_timestep
                plane.reward_per_timestep = 0.0
                continue

            t = self.timestep
            d = plane.velocity*t + 0.5*l_accel[i]*t**2

            if plane.mode == Mode.PUSHBACK_READY:
                plane.mode = Mode.PUSHBACK

            if plane.mode == Mode.PUSHBACK:
                plane.velocity = Aircraft.velocity_pb
                assert plane.velocity == Aircraft.velocity_pb, "Error: pushback velocity" # プッシュバック時は速度一定
                original_t = t
                d = plane.velocity*t
                d_to_v = utils.distance_between(plane.coord, plane.v)
                while d >= d_to_v:
                    t_to_v = d_to_v / plane.velocity
                    t -= t_to_v

                    # ここにRELEASE_PUSHBACKに移行するかどうかの判定を書く
                    v1 = (plane.u[0] - plane.v[0], plane.u[1] - plane.v[1])
                    v2 = (plane.v[0] - plane.next_coords[2][0], plane.v[1] - plane.next_coords[2][1])
                    if v2[0] == 0.0 or v2[1] == 0.0:
                        #print(f"plane.v: {plane.v}, plane.next_coords[2]: {plane.next_coords[2]}")
                        pass

                    # 次のvに到達するとトーイングカー取り外しが始まる場合
                    if abs(utils.angle_between(v1, v2)) > Aircraft.allowed_rot_pb:
                        plane.mode = Mode.RELEASE_PUSHBACK
                        plane.u_id = plane.next_coords_ids[1]
                        plane.u = utils.node_id_to_coord(plane.u_id, self.airport.graph)
                        plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                        plane.coord = list(plane.v)
                    # プッシュバックが続く場合
                    else:
                        plane.u_id = plane.next_coords_ids[0]
                        plane.v_id = plane.next_coords_ids[1]
                        plane.u = utils.node_id_to_coord(plane.u_id, self.airport.graph)
                        plane.v = utils.node_id_to_coord(plane.v_id, self.airport.graph)
                        plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                        plane.coord = list(plane.u)

                    plane.next_coords_ids.pop(0)
                    plane.next_coords.pop(0)


                    if plane.mode == Mode.RELEASE_PUSHBACK:
                        break

                    d -= d_to_v
                    d_to_v = utils.distance_between(plane.coord, plane.v)

                plane.time_since_appearance += original_t - t
                plane.add_time_penalty2(original_t - t)

                if plane.mode == Mode.PUSHBACK:
                    plane.coord[0] += d * (plane.v[0] - plane.coord[0]) / utils.distance_between(plane.coord, plane.v)
                    plane.coord[1] += d * (plane.v[1] - plane.coord[1]) / utils.distance_between(plane.coord, plane.v)

            if plane.mode == Mode.RELEASE_PUSHBACK:
                plane.velocity = 0.0
                assert plane.velocity == 0.0, "plane velocity should be zero when RELEASE_PUSHBACK"
                if plane.tow_car_removal_remaining_time > t: # トーイングカー取り外しが終わらない場合
                    plane.tow_car_removal_remaining_time -= t
                    plane.time_since_appearance += t
                    plane.add_time_penalty2(t)
                else: # トーイングカー取り外しが終わる場合
                    plane.mode = Mode.TAXI
                    plane.time_since_appearance += plane.tow_car_removal_remaining_time
                    plane.add_time_penalty2(plane.tow_car_removal_remaining_time)
                    t -= plane.tow_car_removal_remaining_time # tを減らして下のTAXIモードの場合で処理させるように
                    plane.tow_car_removal_remaining_time = 0.0

            if plane.mode == Mode.LANDING:
                t_land = self.timestep
                cos = (plane.runway.exit_point[0] - plane.runway.entry_threshold[0]) / utils.distance_between(plane.runway.exit_point, plane.runway.entry_threshold)
                sin = (plane.runway.exit_point[1] - plane.runway.entry_threshold[1]) / utils.distance_between(plane.runway.exit_point, plane.runway.entry_threshold)
                #print(f"v: {plane.velocity}, t_land: {t_land}, cos: {cos}, sin: {sin}")

                # 着陸機がthresholdをまだ通過してない場合 (減速はしない)
                if plane.next_coords_ids[0] == plane.runway.entry_threshold_id:
                    if plane.velocity*t_land < utils.distance_between(plane.coord, plane.runway.entry_threshold):
                        plane.coord[0] += plane.velocity*t_land * cos
                        plane.coord[1] += plane.velocity*t_land * sin
                    else:
                        t_land -= utils.distance_between(plane.coord, plane.runway.entry_threshold) / plane.velocity
                        plane.coord = list(plane.runway.entry_threshold)
                        plane.u = plane.next_coords[1]
                        plane.v = plane.next_coords[0]
                        plane.u_id = plane.next_coords_ids[1]
                        plane.v_id = plane.next_coords_ids[0]
                        plane.next_coords.pop(0)
                        plane.next_coords_ids.pop(0)

                # 着陸機がthresholdを通過済の場合 (減速をする)
                if not plane.next_coords_ids[0] == plane.runway.entry_threshold_id:
                    # タキシング開始速度まで減速しない場合
                    if plane.velocity-Aircraft.LANDING_DEC*t_land > Aircraft.MAX_V:
                        travel_dist = t_land*(plane.velocity+(plane.velocity-Aircraft.LANDING_DEC*t_land))/2
                        dist = 0.0
                        count = 0
                        while dist < travel_dist:
                            dist += utils.distance_between(plane.coord, plane.next_coords[0]) if count == 0 else utils.distance_between(plane.next_coords[count-1], plane.next_coords[count])
                            count += 1

                        plane.coord[0] += travel_dist * cos
                        plane.coord[1] += travel_dist * sin
                        plane.velocity -= Aircraft.LANDING_DEC*t_land

                        if count > 1:
                            plane.u = plane.next_coords[count-1]
                            plane.v = plane.next_coords[count-2]
                            plane.u_id = plane.next_coords_ids[count-1]
                            plane.v_id = plane.next_coords_ids[count-2]
                            for _ in range(count-1):
                                plane.next_coords.pop(0)
                                plane.next_coords_ids.pop(0)
                    # タキシングが開始できる速度まで減速する場合
                    else:
                        t_bar = (plane.velocity - Aircraft.MAX_V) / Aircraft.LANDING_DEC # 速度をMAX_Vまで落とすのにかかる時間 (t_land >= t_bar)
                        travel_dist = t_bar*(plane.velocity+(plane.velocity-Aircraft.LANDING_DEC*t_bar))/2
                        dist = 0.0
                        count = 0
                        while dist >= travel_dist:
                            dist += utils.distance_between(plane.coord, plane.next_coords[0]) if count == 0 else utils.distance_between(plane.next_coords[count-1], plane.next_coords[count])
                            count += 1

                        plane.coord[0] += travel_dist * cos
                        plane.coord[1] += travel_dist * sin
                        plane.velocity = Aircraft.MAX_V

                        if count > 1:
                            plane.u = plane.next_coords[count-1]
                            plane.v = plane.next_coords[count-2]
                            plane.u_id = plane.next_coords_ids[count-1]
                            plane.v_id = plane.next_coords_ids[count-2]
                            for _ in range(count-1):
                                plane.next_coords.pop(0)
                                plane.next_coords_ids.pop(0)
                        plane.mode = Mode.TAXI
                        t = t_land - t_bar


            if plane.velocity + l_accel[i] * t < 0: # 時間tの間に速さが0になる場合
                d = plane.velocity*(-plane.velocity/l_accel[i]) + 0.5*l_accel[i]*(-plane.velocity/l_accel[i])**2
            elif plane.velocity + l_accel[i] * t > Aircraft.MAX_V: # 時間tの間に速さがタキシングの最大速度を超える場合
                t_vmax = (Aircraft.MAX_V - plane.velocity) / l_accel[i] # MAX_Vになる時間
                d = 0.5 * (plane.velocity + Aircraft.MAX_V) * t_vmax + Aircraft.MAX_V * (t - t_vmax) # (t_vmaxまでに進む距離) + (t_vmaxからtまでに進む距離)
            else: # それ以外
                d = plane.velocity*t + 0.5*l_accel[i]*t**2 # t==self.timestepとは限らないのでdを再計算
            if plane.mode == Mode.TAXI:
                original_t = t
                d_to_u = utils.distance_between(plane.coord, plane.u)
                while d >= d_to_u:
                    t_to_u = (math.sqrt(plane.velocity**2 + 2*l_accel[i]*d_to_u) - plane.velocity) / l_accel[i]
                    t -= t_to_u


                    # ここでTAKEOFFに移行するかどうか判定
                    if plane.u_id in plane.runway.takeoff_starting_points_id:
                        idx = plane.runway.takeoff_starting_points_id.index(plane.u_id)
                        if plane.v_id in plane.runway.approaching_points_id[idx]:
                            # 他機体が滑走路上にいる場合はTAKEOFF_READYにする
                            #if len(plane.runway.occupied_by) >= 2 or ( len(plane.runway.occupied_by) == 1 and plane not in plane.runway.occupied_by ):
                                # 自機がいる位置から滑走路の終端までの間に他機体がいるかを判定する （実はairport.planesに収納されている機体の順番に左右されるので後で改修した方がいい）
                                #two_points1 = utils.find_perpendicular_points(plane.runway.entry_point, plane.runway.exit_point, plane.u, 75)
                                #two_points2 = utils.find_perpendicular_points(plane.runway.entry_point, plane.runway.exit_point, plane.runway.exit_point, 75)
                                #safe_area = utils.sort_points_into_rectangle([two_points1[0], two_points1[1], two_points2[0], two_points2[1]])
                                #for pl in plane.runway.occupied_by:
                                    #if utils.is_point_inside_convex_quadrilateral(safe_area, pl.coord):
                                        #plane.mode = Mode.TAKEOFF_READY
                                        #break
                            # 他機体が滑走路上にいない場合はTAKEOFFにする
                            #else:
                                #plane.mode = Mode.TAKEOFF
                            plane.mode = Mode.TAKEOFF
                            plane.u_id = plane.runway.exit_point_id
                            plane.reward_per_timestep += 1.0

                    # 到着機がスポットに入ったかを判定
                    elif (not plane.is_departure) and len(plane.next_coords_ids) == 1:
                        plane.mode = Mode.DONE
                        plane.coord = [0.0, 0.0]
                        plane.velocity = 0.0
                        if plane.spot is not None:
                            plane.spot.is_available = True
                        plane.reward_per_timestep += 1.0

                        break


                    """ if len(plane.next_coords_ids) < 5:
                        print(f"i: {i}, n_ids: {plane.next_coords_ids}") """
                    plane.v_id = plane.next_coords_ids[0]
                    if plane.mode == Mode.TAXI:
                        plane.u_id = plane.next_coords_ids[1]
                    plane.v = utils.node_id_to_coord(plane.v_id, self.airport.graph)
                    plane.u = utils.node_id_to_coord(plane.u_id, self.airport.graph)
                    plane.rotation = utils.uv_to_rot(plane.u, plane.v)
                    plane.coord = list(plane.v)
                    if plane.mode == Mode.TAKEOFF_READY:
                        plane.velocity = 0.0
                    else:
                        plane.velocity = utils.clip(plane.velocity+l_accel[i]*t_to_u, 0.0, Aircraft.MAX_V)

                    if plane.mode == Mode.TAKEOFF or plane.mode == Mode.TAKEOFF_READY:
                        break

                    plane.next_coords.pop(0)
                    plane.next_coords_ids.pop(0)

                    d -= d_to_u
                    d_to_u = utils.distance_between(plane.coord, plane.u)


                if plane.mode == Mode.TAXI: # モードがTAKEOFFに移行していれば以下の処理達はスキップされる
                    plane.coord[0] += d * (plane.u[0] - plane.coord[0]) / utils.distance_between(plane.coord, plane.u)
                    plane.coord[1] += d * (plane.u[1] - plane.coord[1]) / utils.distance_between(plane.coord, plane.u)
                    plane.velocity = utils.clip(plane.velocity+l_accel[i]*t, 0.0, Aircraft.MAX_V)
                    plane.time_since_appearance += original_t
                    plane.add_time_penalty2(original_t)
                elif plane.mode == Mode.TAKEOFF_READY:
                    plane.time_since_appearance += original_t
                    plane.add_time_penalty2(original_t)
                elif plane.mode == Mode.TAKEOFF:
                    plane.time_since_appearance += original_t - t
                    plane.add_time_penalty2(original_t - t)

            if plane.mode == Mode.TAKEOFF_READY:
                if not plane.runway.occupied_by:
                    plane.mode = Mode.TAKEOFF

            if plane.mode == Mode.TAKEOFF:
                # 加速度2[m/s^2]ぐらいでmoveしていこう。静止状態から2kmで250km/hぐらいまで加速する
                a = 2
                traveling_dist = plane.velocity*t + 0.5*a*t**2
                remaining_dist = utils.distance_between(plane.coord, plane.runway.exit_point)

                if traveling_dist >= remaining_dist: # 消失ポイントまで到達した場合
                    t_mode = (-plane.velocity + math.sqrt(plane.velocity**2 + 2*a*remaining_dist)) / a
                    plane.time_since_appearance += t_mode
                    # plane.add_time_penalty2(t_mode)

                    plane.mode = Mode.DONE
                    plane.coord = [0.0, 0.0]
                    plane.velocity = 0.0
                else: # 消失ポイントまで届かない場合
                    plane.coord[0] += traveling_dist * (plane.u[0] - plane.coord[0]) / utils.distance_between(plane.coord, plane.u)
                    plane.coord[1] += traveling_dist * (plane.u[1] - plane.coord[1]) / utils.distance_between(plane.coord, plane.u)
                    plane.velocity += a * t
                    plane.time_since_appearance += t
                    # plane.add_time_penalty2(t)

            # print(f"plane{i}: {plane.reward_per_timestep}")
            reward += plane.reward_per_timestep
            plane.reward_per_timestep = 0.0

        # タイムステップでの移動を終えた各機体が滑走路内にいるかどうかを更新する処理
        for i, plane in enumerate(self.airport.planes):
            # planeのrunwayと物理的に同じ道を共有するもう一つのrunwayをother_runwayとする
            other_runway = None
            for rway in self.airport.runways:
                if (not rway == plane.runway) and rway.road_id == plane.runway.road_id:
                    other_runway = rway
                    break

            if plane in plane.runway.occupied_by:
                assert plane in other_runway.occupied_by, "Error 1302"
                if not utils.is_point_inside_convex_quadrilateral(plane.runway.runway_boundary, plane.coord) or plane.mode == Mode.DONE:
                    plane.runway.occupied_by.remove(plane)
                    other_runway.occupied_by.remove(plane)
            elif plane not in plane.runway.occupied_by:
                assert plane not in other_runway.occupied_by, "Error 1307"
                #print(plane.runway.runway_boundary)
                if utils.is_point_inside_convex_quadrilateral(plane.runway.runway_boundary, plane.coord):
                    #print(f"occupied_by: {plane.runway.occupied_by}, adding: {plane}")
                    plane.runway.occupied_by.append(plane)
                    other_runway.occupied_by.append(plane)


        # 離陸機が収容されていた(いる)ことにより使えないスポットのカウントダウンを進める処理
        for spot in self.airport.spots:
            if (not spot.is_available) and spot.is_counting_down:
                spot.become_available_in -= self.timestep
                if spot.become_available_in < 0.0: # 規定時間が過ぎたらスポットを使えるようにする
                    spot.become_available_in = 0.0
                    spot.is_available = True
                    spot.is_counting_down = False

        # 離着陸機をdeployする処理
        if self.n_of_aircraft is not None:
            n_planes = 0
            for plane_slot in self.airport.planes:
                if plane_slot is not None: n_planes += 1
            if n_planes < self.n_of_aircraft: # 常にn機の状態を保つための処理
                for i in range(self.n_of_aircraft - n_planes):
                    self.deploy_dep_plane()
                    # もしくはself.deploy_arr_plane()
        else:
            pass # ランダムに離着陸機体をdeployする処理

        # 衝突を判定してrewardに足す処理 (ゲームリセットもする？)
        if len(self.airport.planes) >= 2:
            plane_combinations = itertools.combinations(self.airport.planes, 2)
            for comb in plane_combinations:
                if (comb[0] is not None and comb[1] is not None) and (not comb[0].mode == Mode.DONE and not comb[1].mode == Mode.DONE):
                    if utils.distance_between(comb[0].coord, comb[1].coord) < 30: # 2機の距離が30m未満なら衝突と判断
                        print(f"{comb[0].comment}と{comb[1].comment}が衝突 {comb[0].mode} {comb[1].mode} {utils.distance_between(comb[0].coord, comb[1].coord)}m")
                        reward -= 1.0 # この報酬の値は要検証
                        end_ep = True

        return self.get_current_state(), reward, end_ep



    # 離陸機を駐機スポットに配置するメソッド. 機体が使うスポット、滑走路を選び、離陸機を配置
    def deploy_dep_plane(self, spot_comment: str | None = None, runway_id: int | None = None) -> Aircraft:
        # availableなスポットをランダムに選ぶ処理
        spot: Spot | None = None
        if spot_comment is None:
            while True:
                assert self.airport.spots, "Error: Env.airport.spots is an empty list."
                spot = random.choice(self.airport.spots)
                if spot.is_available and spot.is_available_for_departure: break
                # 無限ループに入ったとき用の処理が必要?
        else:
            for s in self.airport.spots:
                if s.is_available and s.comment == spot_comment:
                    spot = s
                    break
            if spot is None:
                raise Exception("invalid spot comment")

        # 離陸滑走路を選ぶ処理 (dest_coordを求める処理)
        runway_to_use: Runway | None = None
        if runway_id is None:
            for runway in self.airport.runways:
                if runway.id == 0:
                    runway_to_use = runway # runwayのidが0のものを使うことにする (福岡空港なら16)
                    break
        else:
            for runway in self.airport.runways:
                if runway.id == runway_id:
                    runway_to_use = runway
                    break
            if runway_to_use is None:
                raise Exception("invalid runway ID")

        # uとvの座標とノードIDを取得し角度を算出する処理
        neighbor_node_id = list(self.airport.graph.neighbors(spot.node_id))[0] # スポットノードと繋がっているノード
        assert len(list(self.airport.graph.neighbors(spot.node_id))) == 1, f"Caution: there are more than one neighbor. spot.comment: {spot.comment}" # len(neighbors)は1のはず

        u = utils.llCoord((self.airport.graph.nodes[spot.node_id]["x"], self.airport.graph.nodes[spot.node_id]["y"])).xy
        v = utils.llCoord((self.airport.graph.nodes[neighbor_node_id]["x"], self.airport.graph.nodes[neighbor_node_id]["y"])).xy
        rot = utils.uv_to_rot(u, v)

        plane = Aircraft(spot.coord, Mode.PUSHBACK_READY, dest_coord=runway_to_use.takeoff_starting_points[0],\
                 u=u, v=v, u_id=spot.node_id, v_id=neighbor_node_id, is_departure=True, rot=rot, spot=spot, runway=runway_to_use)

        plane.tow_car_removal_remaining_time = 10.0 # トーイングカーの取り外しにかかる時間を30秒とおく

        spot.is_available = False

        plane.set_standard_stay_time(self.airport.graph)

        if self.n_of_aircraft is not None:
            for i, plane_slot in enumerate(self.airport.planes):
                if plane_slot is None:
                    self.airport.planes[i] = plane
                    break
        else:
            plane.register(self.airport)

        return plane


    def deploy_arr_plane(self) -> Aircraft:
        while True:
            spot: Spot = random.choice(self.airport.spots)
            if spot.is_available and spot.is_available_for_arrival: break
            # 無限ループに入ったとき用の処理が必要?

        # 着陸滑走路を選ぶ処理 (dest_coordを求める処理)
        for runway in self.airport.runways:
            if runway.id == 0: runway_to_use = runway # runwayのidが0のものを使うことにする (福岡空港なら16)

        # 着陸機の初期速度 70m/s = 252km/h
        initial_v = 70.0

        # entry_thresholdからの距離(初期位置)は初期速度×2分
        dist_from_th = initial_v * 120

        u = runway_to_use.entry_point
        u_id = runway_to_use.entry_point_id
        rot = utils.uv_to_rot(runway_to_use.exit_point, runway_to_use.entry_point)

        cos = (runway_to_use.entry_threshold[0] - runway_to_use.exit_point[0]) / utils.distance_between(runway_to_use.entry_threshold, runway_to_use.exit_point)
        sin = (runway_to_use.entry_threshold[1] - runway_to_use.exit_point[1]) / utils.distance_between(runway_to_use.entry_threshold, runway_to_use.exit_point)

        initial_coord: coord_xy = [runway_to_use.entry_threshold[0] + dist_from_th*cos, runway_to_use.entry_threshold[1] + dist_from_th*sin]

        plane = Aircraft(initial_coord, Mode.LANDING, dest_coord=spot.coord,\
                 u=u, u_id=u_id, is_departure=False, rot=rot, spot=spot, runway=runway_to_use)
        plane.velocity = initial_v

        plane.next_coords_ids = osmnx.shortest_path(self.airport.graph, runway_to_use.entry_threshold_id, runway_to_use.exit_point_id)
        assert plane.next_coords_ids[0] == runway_to_use.entry_threshold_id and plane.next_coords_ids[-1] == runway_to_use.exit_point_id, "Error"
        plane.next_coords = list(map(lambda id: utils.llCoord((self.airport.graph.nodes[id]["x"], self.airport.graph.nodes[id]["y"])).xy, plane.next_coords_ids))

        spot.is_available = False

        plane.set_standard_stay_time(self.airport.graph)

        if self.n_of_aircraft is not None:
            for i, plane_slot in enumerate(self.airport.planes):
                if plane_slot is None:
                    self.airport.planes[i] = plane
                    break
        else:
            plane.register(self.airport)

        return plane

    def get_current_state(self):
        state = []
        for plane in self.airport.planes:
            rlcoord = utils.RL_Coord.to_rl_coord(plane.coord)
            rldestcoord = utils.RL_Coord.to_rl_coord(plane.dest_coord)
            state += [rlcoord[0], rlcoord[1], plane.velocity, math.sin(math.radians(plane.rotation)), math.cos(math.radians(plane.rotation)), rldestcoord[0], rldestcoord[1], plane.time_since_appearance/3600, *Mode.to_onehot_vec(plane.mode)]

        return state


    def reset(self):
        if self.n_of_aircraft is not None:
            self.airport.planes = [None] * self.n_of_aircraft # 登録されている機体リストを新しい空リストで置き換え

        # 全てのスポットを初期状態に戻す
        for spot in self.airport.spots:
            spot.is_available = True
            spot.become_available_in = 0.0
            spot.is_counting_down = False
            spot.occupying_plane = None

        for rwy in self.airport.runways:
            rwy.occupied_by = []

        self.scenario_deployH1()

        """ if self.n_of_aircraft is None:
            pass # 適当な機数の離着陸機をdeployする処理
        else:
            # 既定の機体数だけ新たに離着陸機をdeployする
            for i in range(self.n_of_aircraft):
                self.deploy_dep_plane().register(self.airport)
                # self.deploy_arr_plane """

        #-------------------------fixed_route用の設定-----------------------
        """ self.airport.planes = [self.deploy_dep_plane(spot_comment="dom 11 8", runway_id=0), self.deploy_dep_plane(spot_comment="int 21 58", runway_id=0)]

        # next_coords_idとnext_coordsの設定
        self.airport.planes[0].next_coords_ids = osmnx.shortest_path(self.airport.graph, osmnx.nearest_nodes(self.airport.graph, 130.44716395, 33.59800788), osmnx.nearest_nodes(self.airport.graph, 130.443487108, 33.596465289))
        self.airport.planes[0].next_coords_ids.pop(0)
        self.airport.planes[0].next_coords = utils.node_id_to_coord(self.airport.planes[0].next_coords_ids, self.airport.graph)
        self.airport.planes[1].next_coords_ids = osmnx.shortest_path(self.airport.graph, osmnx.nearest_nodes(self.airport.graph, 130.4462525,33.5836832), osmnx.nearest_nodes(self.airport.graph, 130.443487108, 33.596465289))
        self.airport.planes[1].next_coords_ids.pop(0)
        self.airport.planes[1].next_coords = utils.node_id_to_coord(self.airport.planes[1].next_coords_ids, self.airport.graph) """
        #-------------------------------------------------------------------

        return self.get_current_state()


    def render(self) -> tuple:
        # fig, ax = osmnx.plot_graph(self.airport.graph, bgcolor="w", node_color="#808080", edge_color="#808080", show=False, close=False)
        fig, ax = osmnx.plot_graph(self.airport.graph, node_size=9, show=False, close=False)
        for aircraft in self.airport.planes:
            coord = utils.xyCoord((aircraft.coord[0], aircraft.coord[1]))
            utils.plot_triangle(ax, rotation_degree=aircraft.rotation, scale=0.0005, position=coord.latlon)
        plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
        print("X-axis range: ", ax.get_xlim())
        print("Y-axis range: ", ax.get_ylim())
        plt.show()
        return fig, ax

    def update(self, frame, fig: matplotlib.figure.Figure, ax: matplotlib.axes.Axes, orders: list[list[coord_xy]]):
        for i in range(len(ax.patches)):
            ax.patches[0].remove()
        self.interpret_actions(orders[frame])
        self.step()
        for aircraft in self.airport.planes: # 登録されている機体をプロット 角度も考慮
            coord = utils.xyCoord((aircraft.coord[0], aircraft.coord[1]))
            utils.plot_triangle(ax, aircraft.rotation, 0.0005, coord.latlon)
            print(f"{frame}: {aircraft.mode}, {len(aircraft.next_coords)}, reward: {aircraft.reward_per_timestep}")
            # ax.scatter(coord.latlon[0], coord.latlon[1], s = 140, marker='P', c = "red", alpha = 0.7)

    def animate(self, orders: list[list[coord_xy]]) -> None: # ordersはタイムステップごとのターゲット
        fig, ax = osmnx.plot_graph(self.airport.graph, node_size=9, bgcolor="w", node_color="#808080", edge_color="#808080", show=False, close=False)
        plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
        ani = animation.FuncAnimation(fig, self.update, frames=range(169), init_func= lambda: None, fargs=(fig, ax, orders))
        ani.save("./movies/animate.mp4", writer="ffmpeg", dpi=100)

    def __update_env(self, frame, fig: matplotlib.figure.Figure, ax: matplotlib.axes.Axes, actorModel):
        COLORS = ["red", "blue", "green"]
        state_tensor = torch.tensor(self.get_current_state(), dtype=torch.float, device=torch.device("cpu")).unsqueeze(0)
        actorModel.eval()
        with torch.no_grad():
            action, _ = actorModel(state_tensor)

        action = action.squeeze(0).detach().clone().cpu().tolist()
        action = [math.tanh(float(i)) for i in action]
        print(action)
        for i in range(self.n_of_aircraft):
            action[2*i], action[2*i+1] = utils.RL_Coord.from_rl_coord((action[2*i], action[2*i+1]))
        action_f = []
        for i in range(self.n_of_aircraft):
            action_f.append([action[2*i], action[2*i+1]])

        """ action_f = []
        for i in range(self.n_of_aircraft):
            cd = utils.llCoord([random.uniform(130.441161576, 130.45996602399998), random.uniform(33.573893604, 33.601661396000004)]).xy
            action_f.append(cd)
        print(action_f) """
        self.interpret_actions(action_f)
        next_observation, reward, done = self.step()

        for _ in range(len(ax.patches)):
            ax.patches[0].remove()
        if frame != 0:
            for _ in range(self.n_of_aircraft):
                ax.collections[-1].remove()

        for i, aircraft in enumerate(self.airport.planes): # 登録されている機体をプロット 角度も考慮
            coord = utils.xyCoord((aircraft.coord[0], aircraft.coord[1]))
            utils.plot_triangle(ax, aircraft.rotation, 0.0005, coord.latlon, COLORS[i])
        for i in range(self.n_of_aircraft): # アクションの座標をプロット
            pt = utils.xyCoord(action_f[i]).latlon
            ax.scatter(*pt, alpha=0.8, marker="1", c=COLORS[i], s=500)


        if done: self.reset()


    def __update_env2(self, frame, fig: matplotlib.figure.Figure, ax: matplotlib.axes.Axes, actorModel):
        COLORS = ["red", "blue", "green"]
        state_tensor = torch.tensor(self.get_current_state(), dtype=torch.float, device=torch.device("cpu")).unsqueeze(0)
        actorModel.eval()
        with torch.no_grad():
            _, _, action = actorModel.sample(state_tensor)

        action = action.squeeze(0).detach().clone().cpu().tolist()
        l_theta = action[:self.n_of_aircraft]
        l_accel = action[self.n_of_aircraft:]

        l_theta = [x*180 for x in l_theta]
        l_accel = [x*1.5 for x in l_accel]
        #print(l_theta, l_accel)

        next_observation, reward, done = self.step2(l_theta, l_accel)

        for _ in range(len(ax.patches)):
            ax.patches[0].remove()

        if frame > 121:
            for _ in range(2): # u, vを消すよう
                ax.collections[-1].remove()

        for i, aircraft in enumerate(self.airport.planes): # 登録されている機体をプロット 角度も考慮
            coord = utils.xyCoord((aircraft.coord[0], aircraft.coord[1]))
            if aircraft.mode == Mode.PUSHBACK:
                utils.plot_triangle2(ax, aircraft.rotation, 0.0005, coord.latlon, COLORS[i], l_theta[i], indicator_col="green")
            elif aircraft.mode == Mode.TAXI:
                utils.plot_triangle2(ax, aircraft.rotation, 0.0005, coord.latlon, COLORS[i], l_theta[i], indicator_col="blue")
            else:
                utils.plot_triangle2(ax, aircraft.rotation, 0.0005, coord.latlon, COLORS[i], l_theta[i])

            if i == 1 and frame > 121:
                ax.scatter(*utils.xyCoord(aircraft.u).latlon, c="red", s=100) #機首u
                ax.scatter(*utils.xyCoord(aircraft.v).latlon, c="blue", s=100) #機尾v

        #print(f"{self.airport.planes[0].coord}, {self.airport.planes[1].coord}")

        if done:
            self.reset()

    def __fixed_route_update_env(self, frame, fig: matplotlib.figure.Figure, ax: matplotlib.axes.Axes, actorModel, total_reward, v_histories):
        file1 = open("./eval_debug1.txt", "a")
        file2 = open("./eval_debug2.txt", "a")
        for i, aircraft in enumerate(self.airport.planes):
            v_histories[i].append([frame, aircraft.velocity, aircraft.mode])

        COLORS = ["red", "blue", "green"]
        state_tensor = torch.FloatTensor(self.get_current_state()).unsqueeze(0).to(torch.device("cpu"))
        actorModel.eval()
        with torch.no_grad():
            #_, _, action = actorModel.sample(state_tensor)
            action, _, _, mean_org, std, x_t = actorModel.sample(state_tensor)

        action = action.cpu().detach().numpy().reshape(-1)
        #action = action.squeeze(0).detach().clone().cpu().tolist()

        l_accel = [x*1.5 for x in action] # 加速度は-1.5~1.5 m/s^2
        file2.write(f"{frame}: s{self.get_current_state()} f({x_t.tolist()[0]}, {mean_org.tolist()[0]}, {std.tolist()[0]}, {l_accel})\n")
        file2.close()
        # print(l_accel)

        next_observation, reward, done = self.fixed_route_step(l_accel)
        print(f"total + step: {total_reward[0]} + {reward} = {total_reward[0]+reward}")
        file1.write(f"{frame}: {total_reward[0]} + {reward} = {total_reward[0]+reward}\n")
        file1.close()
        total_reward[0] += reward


        for _ in range(len(ax.patches)):
            ax.patches[0].remove()


        for i, aircraft in enumerate(self.airport.planes): # 登録されている機体をプロット 角度も考慮
            coord = utils.xyCoord((aircraft.coord[0], aircraft.coord[1]))
            if aircraft.mode == Mode.PUSHBACK:
                utils.plot_triangle(ax, aircraft.rotation, 0.0004, coord.latlon, "red")
            elif aircraft.mode == Mode.RELEASE_PUSHBACK:
                utils.plot_triangle(ax, aircraft.rotation, 0.0004, coord.latlon, "green")
            elif aircraft.mode == Mode.TAXI:
                utils.plot_triangle(ax, aircraft.rotation, 0.0004, coord.latlon, "blue")
            elif aircraft.mode == Mode.DONE:
                pass
            else:
                utils.plot_triangle(ax, aircraft.rotation, 0.0004, coord.latlon, "blue")



        if done:
            self.reset()

    # 訓練済みのモデルを環境でテストし動画を作るメソッド
    def test_model(self, actorModel, n_steps=1800, filepath="./movies/test_animate.mp4"):
        fig, ax = osmnx.plot_graph(self.airport.graph, figsize=(5,8), node_size=9, bgcolor="#F3F3F3", node_color="#808080", edge_color="#808080", show=False, close=False)

        # 計算した範囲を軸の範囲として設定
        ax.set_xlim(130.441477997, 130.459649603)
        ax.set_ylim(33.5743608505, 33.6011941495)

        ax.scatter(130.441477997, 33.5743608505) # 左下に点を打つ
        ax.scatter(130.459649603, 33.6011941495) # 右下に点を打つ

        plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
        #print(ax.collections.index(obj))

        ani = animation.FuncAnimation(fig, self.__update_env2, frames=range(n_steps), init_func= lambda: None, fargs=(fig, ax, actorModel))
        ani.save(filepath, writer="ffmpeg", dpi=100)


    # 訓練済みのモデルを環境でテストし動画を作るメソッド (経路固定版)
    def fixed_route_test_model(self, actorModel, n_steps=1800, filepath="./movies_fixed_route/test_animate.mp4"):
        #figsize = (5, 8) # 福岡空港用
        figsize = (12, 10) # 羽田空港用
        fig, ax = osmnx.plot_graph(self.airport.graph, figsize=figsize, node_size=9, bgcolor="#F3F3F3", node_color="#808080", edge_color="#808080", show=False, close=False)

        # 計算した範囲を軸の範囲として設定
        # ------------- 福岡空港用の設定 -------------
        #ax.set_xlim(130.441477997, 130.459649603)
        #ax.set_ylim(33.5743608505, 33.6011941495)
        # -------------------------------------------

        # ------------- 羽田空港用の設定 -------------
        ax.set_xlim(139.7543226, 139.82205)
        ax.set_ylim(35.5240274, 35.5686313)
        # -------------------------------------------

        plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
        #print(ax.collections.index(obj))

        reward = [0.0]
        v_histories = [[] for _ in range(self.n_of_aircraft)]
        ani = animation.FuncAnimation(fig, self.__fixed_route_update_env, frames=range(n_steps), init_func= lambda: None, fargs=(fig, ax, actorModel, reward, v_histories))
        ani.save(filepath, writer="ffmpeg", dpi=100)
        print(f"total reward: {reward[0]}")

        for i, v_history in enumerate(v_histories):
            with open("./velocity_CSVs/velocity_"+str(i)+".csv", "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerows(v_history)