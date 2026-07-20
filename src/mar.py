import numpy as np


def euclidean_distance(p1, p2):
    return np.linalg.norm(
        np.array(p1) - np.array(p2)
    )


def calculate_mar(mouth_points):

    """
    Mouth points:
    [P1,P2,P3,P4,P5,P6,P7,P8]
    """


    A = euclidean_distance(
        mouth_points[1],
        mouth_points[7]
    )


    B = euclidean_distance(
        mouth_points[2],
        mouth_points[6]
    )


    C = euclidean_distance(
        mouth_points[3],
        mouth_points[5]
    )


    D = euclidean_distance(
        mouth_points[0],
        mouth_points[4]
    )


    mar = (A + B + C) / (3.0 * D)


    return mar