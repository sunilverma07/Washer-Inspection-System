import sys
import os
import numpy as np
import cv2

# iRAYPLE / MVS Python SDK path
MVS_PATH = r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"

if MVS_PATH not in sys.path:
    sys.path.append(MVS_PATH)

from MvCameraControl_class import *


class PixelType_Gvsp_Mono8:
    pass


class Camera:

    def __init__(self):
        self.cam = MvCamera()
        self.device_list = None
        self.payload_size = 0
        self.data_buf = None

    def open(self):

        # Find cameras
        device_list = MV_CC_DEVICE_INFO_LIST()

        ret = MvCamera.MV_CC_EnumDevices(
            MV_GIGE_DEVICE | MV_USB_DEVICE,
            device_list
        )

        if ret != 0:
            print(f"Camera enumeration failed: {ret}")
            return False

        if device_list.nDeviceNum == 0:
            print("ERROR: No iRAYPLE/MVS camera found.")
            return False

        print(f"Camera(s) found: {device_list.nDeviceNum}")

        # Use first camera
        st_device = cast(
            device_list.pDeviceInfo[0],
            POINTER(MV_CC_DEVICE_INFO)
        ).contents

        # Create camera handle
        ret = self.cam.MV_CC_CreateHandle(st_device)

        if ret != 0:
            print(f"Create handle failed: {ret}")
            return False

        # Open camera
        ret = self.cam.MV_CC_OpenDevice(
            MV_ACCESS_Exclusive,
            0
        )

        if ret != 0:
            print(f"Open camera failed: {ret}")
            return False

        # For GigE camera
        if st_device.nTLayerType == MV_GIGE_DEVICE:

            packet_size = self.cam.MV_CC_GetOptimalPacketSize()

            if packet_size > 0:
                self.cam.MV_CC_SetIntValue(
                    "GevSCPSPacketSize",
                    packet_size
                )

        # Continuous acquisition
        self.cam.MV_CC_SetEnumValue(
            "TriggerMode",
            MV_TRIGGER_MODE_OFF
        )

        # Get image payload size
        st_param = MVCC_INTVALUE()

        ret = self.cam.MV_CC_GetIntValue(
            "PayloadSize",
            st_param
        )

        if ret != 0:
            print(f"Payload size error: {ret}")
            return False

        self.payload_size = st_param.nCurValue

        self.data_buf = (c_ubyte * self.payload_size)()

        # Start grabbing
        ret = self.cam.MV_CC_StartGrabbing()

        if ret != 0:
            print(f"Start grabbing failed: {ret}")
            return False

        print("iRAYPLE camera opened successfully.")

        return True

    def read(self):

        if self.data_buf is None:
            return None

        frame_info = MV_FRAME_OUT_INFO_EX()

        ret = self.cam.MV_CC_GetOneFrameTimeout(
            self.data_buf,
            self.payload_size,
            frame_info,
            1000
        )

        if ret != 0:
            print("Frame capture failed.")
            return None

        width = frame_info.nWidth
        height = frame_info.nHeight

        # Convert raw image buffer to numpy
        image = np.frombuffer(
            self.data_buf,
            dtype=np.uint8
        )

        # Handle Mono8
        if frame_info.enPixelType == PixelType_Gvsp_Mono8:

            image = image[:width * height]

            image = image.reshape(
                (height, width)
            )

            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

            return image

        # Handle Bayer formats
        image = image[:width * height]

        image = image.reshape(
            (height, width)
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BayerRG2BGR
        )

        return image

    def release(self):

        try:
            self.cam.MV_CC_StopGrabbing()
        except:
            pass

        try:
            self.cam.MV_CC_CloseDevice()
        except:
            pass

        try:
            self.cam.MV_CC_DestroyHandle()
        except:
            pass

        self.data_buf = None

        cv2.destroyAllWindows()

        print("iRAYPLE camera released.")