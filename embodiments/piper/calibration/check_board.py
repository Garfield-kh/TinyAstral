"""check_board.py SNAPDIR : ChArUco corners and marker ids each of the three cameras sees in a snapshot."""
import sys
import cv2

import calib_common as K

D, board = K.board()
det = cv2.aruco.CharucoDetector(board); mdet = cv2.aruco.ArucoDetector(D)
head, wrist = K.C.cameras()
for name, s in (('head', head), ('left wrist', wrist['left']), ('right wrist', wrist['right'])):
    im = cv2.imread('%s/%s.jpg' % (sys.argv[1], s))
    cc, ci, mc, mi = det.detectBoard(im)
    m2, i2, _ = mdet.detectMarkers(im)
    print(name, 'charuco corners', 0 if ci is None else len(ci), 'markers', None if i2 is None else sorted(i2.ravel().tolist()), flush=True)
