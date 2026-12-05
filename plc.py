from pymodbus.client import ModbusTcpClient


class PLC:

    def __init__(self):
        self.ip = "192.168.1.30"
        self.port = 502

        self.plc = ModbusTcpClient(
            host=self.ip,
            port=self.port
        )

    # ==========================================
    # PLC CONNECT
    # ==========================================
    def connect(self):

        try:
            if self.plc.connect():
                print("PLC Connected")
                return True

            print("PLC Connection Failed")
            return False

        except Exception as e:
            print("PLC Connection Error:", e)
            return False

    # ==========================================
    # WRITE D101
    # ==========================================
    def write_d101(self, value):

        try:
            value = 1 if value else 0

            response = self.plc.write_register(
                address=101,
                value=value,
                device_id=1
            )

            if response.isError():
                print("D101 Write Error")
                return False

            print(f"D101 = {value}")
            return True

        except Exception as e:
            print("D101 Write Error:", e)
            return False

    # ==========================================
    # WRITE D102
    # ==========================================
    def write_d102(self, value):

        try:
            value = 1 if value else 0

            response = self.plc.write_register(
                address=102,
                value=value,
                device_id=1
            )

            if response.isError():
                print("D102 Write Error")
                return False

            print(f"D102 = {value}")
            return True

        except Exception as e:
            print("D102 Write Error:", e)
            return False

    # ==========================================
    # WRITE D103
    # ==========================================
    def write_d103(self, value):

        try:
            value = 1 if value else 0

            response = self.plc.write_register(
                address=103,
                value=value,
                device_id=1
            )

            if response.isError():
                print("D103 Write Error")
                return False

            print(f"D103 = {value}")
            return True

        except Exception as e:
            print("D103 Write Error:", e)
            return False

    # ==========================================
    # WRITE D101-D103 TOGETHER
    # ==========================================
    def write_inspection_result(self, left, center, right):

        try:

            values = [
                1 if left else 0,
                1 if center else 0,
                1 if right else 0
            ]

            response = self.plc.write_registers(
                address=101,
                values=values,
                device_id=1
            )

            if response.isError():
                print("D101-D103 Write Error")
                return False

            print(
                f"D101 = {values[0]} | "
                f"D102 = {values[1]} | "
                f"D103 = {values[2]}"
            )

            return True

        except Exception as e:
            print("D101-D103 Write Error:", e)
            return False

    # ==========================================
    # DISCONNECT
    # ==========================================
    def disconnect(self):

        try:
            self.plc.close()
            print("PLC Disconnected")

        except Exception as e:
            print("PLC Disconnect Error:", e)