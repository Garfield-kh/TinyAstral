"""make_board.py [OUT.png] [--dpi 300] : render the ChArUco board (8x5, 30 mm squares, 22 mm markers, DICT_5X5_100).

Print it at 100% scale (check that a square measures 30 mm) and lay it flat on the table.
"""
import argparse
import cv2

import calib_common as K

ap = argparse.ArgumentParser(); ap.add_argument('out', nargs='?', default='charuco_8x5_30mm.png'); ap.add_argument('--dpi', type=int, default=300)
a = ap.parse_args()
_, board = K.board()
px_per_m = a.dpi / 0.0254
w, h = (int(round(n * K.BOARD_SQUARE_M * px_per_m)) for n in K.BOARD_SQUARES)
margin = int(round(0.01 * px_per_m))
img = board.generateImage((w + 2 * margin, h + 2 * margin), marginSize=margin, borderBits=1)
cv2.imwrite(a.out, img)
print('%s: %dx%d px at %d dpi (%.0f x %.0f mm board)' % (a.out, img.shape[1], img.shape[0], a.dpi,
                                                         K.BOARD_SQUARES[0] * 30, K.BOARD_SQUARES[1] * 30))
