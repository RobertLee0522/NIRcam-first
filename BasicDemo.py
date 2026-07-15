# -- coding: utf-8 --

from PyQt5.QtWidgets import *
from PyQt5.QtCore import QTimer, QObject, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap
from CamOperation_class import CameraOperation
from MvImport.MvCameraControl_class import *
from MvImport.MvErrorDefine_const import *
from MvImport.CameraParams_header import *
from PyUICBasicDemo import Ui_MainWindow
from detect import load_model
from tcp_server import start_tcp_server, get_tcp_server, stop_tcp_server
import sys
import numpy as np
import cv2
from CamOperation_class import set_ai_model, set_ai_parameters_func
from shared_memory_sender import SharedMemorySender
from CamOperation_class import set_shared_memory_sender, set_auto_share
from CamOperation_class import (
    set_boundary_line_positions,
    get_boundary_line_positions,
    set_boundary_filter_enabled,
    is_boundary_filter_enabled,
    Frame_to_rgb
)

# --- 跨執行緒通訊的訊號發射器 ---
class SignalEmitter(QObject):
    original_image_ready = pyqtSignal(np.ndarray)
    processed_image_ready = pyqtSignal(np.ndarray)
    detection_results_ready = pyqtSignal(str)

# --- 全域變數 ---
DEFAULT_MODEL_PATH = r"C:\Users\user1\Desktop\Yolov11\train20\weights\best_yolov11_PET.pt"
ai_model = None

try:
    ai_model = load_model(DEFAULT_MODEL_PATH)
    print("-----------------------------------Entry Yolo-Model-----7 class , material -------------------------")
    if ai_model is not None:
        set_ai_model(ai_model)
        print(f"[INFO] Default AI model loaded: {DEFAULT_MODEL_PATH}")
    else:
        print("Model not found, using default model")
except Exception as e:
    ai_model = None
    print(f"[Error] Failed to load default AI model: {e}")

# AI 檢測參數全域變數
ai_conf_thres = 0.4
ai_imgsz = 640


def TxtWrapBy(start_str, end, all):
    start = all.find(start_str)
    if start >= 0:
        start += len(start_str)
        end = all.find(end, start)
        if end >= 0:
            return all[start:end].strip()


def ToHexStr(num):
    chaDic = {10: 'a', 11: 'b', 12: 'c', 13: 'd', 14: 'e', 15: 'f'}
    hexStr = ""
    if num < 0:
        num = num + 2 ** 32
    while num >= 16:
        digit = num % 16
        hexStr = chaDic.get(digit, str(digit)) + hexStr
        num //= 16
    hexStr = chaDic.get(num, str(num)) + hexStr
    return hexStr


if __name__ == "__main__":
    # --- 全域變數 ---
    deviceList = MV_CC_DEVICE_INFO_LIST()
    cam = MvCamera()
    nSelCamIndex = 0
    obj_cam_operation = 0
    isOpen = False
    isGrabbing = False
    isCalibMode = True
    tcp_status_timer = None
    signals = SignalEmitter()
    global_sender = None
    shared_trigger_count = 0
    RECEIVER_HOST = '127.0.0.1'
    RECEIVER_PORT = 9999

    def xFunc(event):
        global nSelCamIndex
        nSelCamIndex = TxtWrapBy("[", "]", ui.ComboDevices.get())

    def enum_devices():
        global deviceList, obj_cam_operation

        deviceList = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, deviceList)
        if ret != 0:
            strError = "Enum devices fail! ret = :" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
            return ret

        if deviceList.nDeviceNum == 0:
            QMessageBox.warning(mainWindow, "Info", "Find no device", QMessageBox.Ok)
            return ret
        print("Find %d devices!" % deviceList.nDeviceNum)

        devList = []
        for i in range(0, deviceList.nDeviceNum):
            mvcc_dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            if mvcc_dev_info.nTLayerType == MV_GIGE_DEVICE:
                chUserDefinedName = ""
                for per in mvcc_dev_info.SpecialInfo.stGigEInfo.chUserDefinedName:
                    if 0 == per:
                        break
                    chUserDefinedName += chr(per)
                chModelName = ""
                for per in mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName:
                    if 0 == per:
                        break
                    chModelName += chr(per)
                nip1 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0xff000000) >> 24)
                nip2 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x00ff0000) >> 16)
                nip3 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x0000ff00) >> 8)
                nip4 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x000000ff)
                devList.append(
                    f"[{i}]GigE: {chUserDefinedName} {chModelName}({nip1}.{nip2}.{nip3}.{nip4})")
            elif mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
                chUserDefinedName = ""
                for per in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chUserDefinedName:
                    if per == 0:
                        break
                    chUserDefinedName += chr(per)
                chModelName = ""
                for per in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName:
                    if 0 == per:
                        break
                    chModelName += chr(per)
                strSerialNumber = ""
                for per in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chSerialNumber:
                    if per == 0:
                        break
                    strSerialNumber += chr(per)
                devList.append(f"[{i}]USB: {chUserDefinedName} {chModelName}({strSerialNumber})")

        ui.ComboDevices.clear()
        ui.ComboDevices.addItems(devList)
        ui.ComboDevices.setCurrentIndex(0)

    # -----------------------------------------------------------------------
    # FIX: load_ai_model — the original code had a bare `except` block that
    # was placed OUTSIDE the `try`, causing SyntaxError on line 202.
    # The entire body is now inside a single, properly structured try/except.
    # -----------------------------------------------------------------------
    def load_ai_model():
        """Safely load AI model from GUI. Supports .pt and .onnx formats."""
        global ai_model

        weight_path, _ = QFileDialog.getOpenFileName(
            mainWindow,
            "選擇 YOLO 權重檔",
            "",
            "YOLO Model Files (*.pt *.onnx *.engine);;PyTorch Weights (*.pt);;ONNX Models (*.onnx);;TensorRT Engine (*.engine)"
        )
        if not weight_path:   # User cancelled dialog
            return

        try:
            print("=" * 60)
            print(f"[INFO] User selected model: {weight_path}")
            print("=" * 60)

            new_model = load_model(weight_path)

            if new_model is not None:
                ai_model = new_model
                set_ai_model(ai_model)

                
                # Check device info for display
                import torch
                device_type = "CPU"
                device_detail = "使用 CPU 進行推理"
                device_suffix = " [CPU]"
                is_onnx_model = weight_path.lower().endswith('.onnx')
                is_engine_model = weight_path.lower().endswith('.engine')
                try:
                    if is_engine_model:
                        # TensorRT engines are always on GPU
                        device_type = "GPU"
                        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "TensorRT GPU"
                        device_detail = f"使用 TensorRT Engine 進行推理 ({gpu_name})"
                        device_suffix = f" [TRT: {gpu_name}]"
                    elif is_onnx_model and torch.cuda.is_available():
                        device_type = "GPU"
                        gpu_name = torch.cuda.get_device_name(0)
                        device_detail = f"使用 GPU (ONNX Runtime CUDA) 進行推理 ({gpu_name})"
                        device_suffix = f" [GPU: {gpu_name}]"
                    else:
                        model_device = "cpu"
                        if hasattr(new_model, 'device') and new_model.device is not None:
                            model_device = str(new_model.device)
                        elif hasattr(new_model, 'model') and hasattr(new_model.model, 'parameters'):
                            model_device = str(next(new_model.model.parameters()).device)

                        if "cuda" in model_device.lower():
                            device_type = "GPU"
                            gpu_name = torch.cuda.get_device_name(model_device)
                            device_detail = f"使用 GPU 進行推理 ({gpu_name})"
                            device_suffix = f" [GPU: {gpu_name}]"
                except Exception:
                    pass

                mainWindow.setWindowTitle(f"工業相機 AI 檢測應用 V1.5.3{device_suffix}")

                QMessageBox.information(
                    mainWindow,
                    "AI 模型",
                    f"模型載入成功！\n\n路徑: {weight_path}\n執行裝置: {device_type}\n說明: {device_detail}"
                )
                print(f"[INFO] Active AI model changed successfully: {weight_path}")
            else:
                ext = weight_path.lower()
                if ext.endswith('.engine'):
                    QMessageBox.critical(
                        mainWindow,
                        "TensorRT 版本不符",
                        "TensorRT Engine 載入失敗！\n\n"
                        "原因：.engine 檔案是在不同版本的 TensorRT 上編譯的。\n\n"
                        "解決方法：在這台機器上重新匯出 Engine：\n"
                        "  yolo export model=best.pt format=engine device=0 half=True\n\n"
                        "原本的模型仍然保留，不會被覆蓋。"
                    )
                elif ext.endswith('.pt'):
                    QMessageBox.critical(
                        mainWindow,
                        "Ultralytics 版本不符",
                        "PyTorch 模型載入失敗！\n\n"
                        "原因：模型是用不同版本的 Ultralytics 儲存的，\n"
                        "目前安裝的版本缺少必要的模型類別。\n\n"
                        "解決方法 1 — 升級 Ultralytics：\n"
                        "  pip install ultralytics --upgrade\n\n"
                        "解決方法 2 — 在訓練機器上匯出為 ONNX：\n"
                        "  yolo export model=best.pt format=onnx\n\n"
                        "原本的模型仍然保留，不會被覆蓋。"
                    )
                else:
                    QMessageBox.warning(
                        mainWindow,
                        "AI 模型",
                        "模型載入失敗！\n\n原本的模型仍然保留，不會被覆蓋。"
                    )
                print("[WARNING] New model failed to load. Previous model was kept.")

        except Exception as e:
            QMessageBox.critical(
                mainWindow,
                "AI 模型",
                f"模型載入失敗！\n\n錯誤訊息:\n{str(e)}\n\n原本的模型仍然保留，不會被覆蓋。"
            )
            print(f"[ERROR] Failed to load selected model: {e}")

    def update_ai_parameters():
        """更新AI檢測參數"""
        global ai_conf_thres, ai_imgsz

        try:
            conf_value = float(ui.edtConfThres.text())
            if 0.0 <= conf_value <= 1.0:
                ai_conf_thres = conf_value
            else:
                QMessageBox.warning(mainWindow, "參數錯誤", "信心指數必須介於 0.0 到 1.0 之間！")
                ui.edtConfThres.setText(str(ai_conf_thres))
                return

            imgsz_value = int(ui.edtImgSize.text())
            if imgsz_value > 0 and imgsz_value % 32 == 0:
                ai_imgsz = imgsz_value
            else:
                QMessageBox.warning(mainWindow, "參數錯誤", "影像大小必須是正數且為32的倍數！\n建議值: 320, 640, 1280")
                ui.edtImgSize.setText(str(ai_imgsz))
                return

            QMessageBox.information(mainWindow, "參數更新",
                f"AI檢測參數已更新：\n信心指數: {ai_conf_thres}\n影像大小: {ai_imgsz}")
            update_ai_param_display()

        except ValueError:
            QMessageBox.warning(mainWindow, "參數錯誤", "請輸入有效的數值！")

    def reset_ai_parameters():
        """重設AI檢測參數為預設值"""
        global ai_conf_thres, ai_imgsz
        ai_conf_thres = 0.4
        ai_imgsz = 1280
        ui.edtConfThres.setText(str(ai_conf_thres))
        ui.edtImgSize.setText(str(ai_imgsz))
        update_ai_param_display()
        QMessageBox.information(mainWindow, "參數重設", "AI檢測參數已重設為預設值！")

    def update_ai_param_display():
        """更新顯示目前的AI參數"""
        ui.lblCurrentParams.setText(f"目前參數 - 信心指數: {ai_conf_thres}, 影像大小: {ai_imgsz}")

    def get_ai_parameters():
        """供其他模組使用的函數，回傳目前的AI參數"""
        global ai_conf_thres, ai_imgsz
        try:
            conf_value = float(ui.edtConfThres.text())
            imgsz_value = int(ui.edtImgSize.text())
            if 0.0 <= conf_value <= 1.0 and imgsz_value > 0 and imgsz_value % 32 == 0:
                ai_conf_thres = conf_value
                ai_imgsz = imgsz_value
                update_ai_param_display()
        except Exception as e:
            print(f"[AI Params] Failed to sync from UI, using current values: {e}")
        return ai_conf_thres, ai_imgsz

    def start_tcp_server_func():
        """啟動TCP伺服器"""
        try:
            host = ui.edtTcpHost.text() if ui.edtTcpHost.text() else 'localhost'
            port = int(ui.edtTcpPort.text()) if ui.edtTcpPort.text() else 8888

            if start_tcp_server(host, port):
                QMessageBox.information(mainWindow, "TCP 伺服器",
                    f"TCP伺服器已啟動\n位址: {host}:{port}\n等待 LabVIEW 連接...")
                ui.bnStartTCP.setEnabled(False)
                ui.bnStopTCP.setEnabled(True)

                global tcp_status_timer
                if tcp_status_timer is None:
                    tcp_status_timer = QTimer()
                    tcp_status_timer.timeout.connect(update_tcp_status)
                tcp_status_timer.start(1000)
            else:
                QMessageBox.warning(mainWindow, "TCP 伺服器", "TCP伺服器啟動失敗！")
        except Exception as e:
            QMessageBox.warning(mainWindow, "TCP 伺服器", f"啟動失敗: {str(e)}")

    def stop_tcp_server_func():
        """停止TCP伺服器"""
        try:
            stop_tcp_server()
            QMessageBox.information(mainWindow, "TCP 伺服器", "TCP伺服器已停止")
            ui.bnStartTCP.setEnabled(True)
            ui.bnStopTCP.setEnabled(False)

            global tcp_status_timer
            if tcp_status_timer:
                tcp_status_timer.stop()

            if hasattr(ui, 'lblTcpStatus'):
                ui.lblTcpStatus.setText("TCP: 未連接")

        except Exception as e:
            QMessageBox.warning(mainWindow, "TCP 伺服器", f"停止失敗: {str(e)}")

    def update_tcp_status():
        """更新TCP連接狀態"""
        tcp_server = get_tcp_server()
        if tcp_server and hasattr(ui, 'lblTcpStatus'):
            status = tcp_server.get_connection_status()
            if status['client_connected']:
                ui.lblTcpStatus.setText(f"TCP: LabVIEW已連接 (觸發次數: {status['trigger_count']})")
                ui.lblTcpStatus.setStyleSheet("color: green; font-weight: bold;")
            elif status['server_running']:
                ui.lblTcpStatus.setText("TCP: 等待LabVIEW連接...")
                ui.lblTcpStatus.setStyleSheet("color: orange; font-weight: bold;")
            else:
                ui.lblTcpStatus.setText("TCP: 伺服器未啟動")
                ui.lblTcpStatus.setStyleSheet("color: red; font-weight: bold;")

    def update_shared_memory_ui():
        """更新共享記憶體連接狀態"""
        global global_sender, shared_trigger_count

        if global_sender is not None:
            try:
                count = getattr(global_sender, 'trigger_count', 0)
                ui.lblSharedMemStatus.setText(f"共享記憶體: 已啟動 (已傳送 {count} 幀)")
                ui.lblSharedMemStatus.setStyleSheet("color: green; font-weight: bold;")
            except Exception:
                ui.lblSharedMemStatus.setText("共享記憶體: 已啟動 (狀態未知)")
                ui.lblSharedMemStatus.setStyleSheet("color: orange; font-weight: bold;")
        else:
            ui.lblSharedMemStatus.setText("共享記憶體: 未啟動")
            ui.lblSharedMemStatus.setStyleSheet("color: red; font-weight: bold;")

    def start_shared_memory():
        """啟動共享記憶體發送器"""
        global global_sender, shared_trigger_count

        try:
            host = ui.edtSharedMemHost.text() or '127.0.0.1'
            port = int(ui.edtSharedMemPort.text() or '9999')
            print(f"嘗試連接到 {host}:{port}")

            if global_sender is None:
                global_sender = SharedMemorySender(host, port)
                if not global_sender.is_connected():
                    QMessageBox.warning(mainWindow, "連接失敗",
                        "無法連接到接收端！\n請確認：\n"
                        "1. 接收端程式 (receiver.py) 已啟動\n"
                        "2. IP 和端口設置正確")
                    global_sender = None
                    return

                if not hasattr(global_sender, 'trigger_count'):
                    global_sender.trigger_count = 0
                shared_trigger_count = 0

                set_shared_memory_sender(global_sender)

                QMessageBox.information(mainWindow, "共享記憶體",
                    f"共享記憶體已啟動！\n\n"
                    f"目標位址: {host}:{port}\n"
                    f"請確保接收端程式 (receiver.py) 已在運行\n\n"
                    f"提示: 可在「共享記憶體控制」頁籤中\n"
                    f"啟用「自動分享」或使用「手動分享」")

                ui.bnStartSharedMem.setEnabled(False)
                ui.bnStopSharedMem.setEnabled(True)
                ui.chkAutoShare.setEnabled(True)
                ui.bnManualShare.setEnabled(True)

                update_shared_memory_ui()
            else:
                QMessageBox.warning(mainWindow, "共享記憶體", "發送器已在運行中！")

        except Exception as e:
            QMessageBox.critical(mainWindow, "共享記憶體", f"啟動失敗:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def stop_shared_memory():
        """停止共享記憶體發送器"""
        global global_sender

        try:
            if global_sender is not None:
                set_auto_share(False)
                ui.chkAutoShare.setChecked(False)
                set_shared_memory_sender(None)

                try:
                    global_sender.close()
                except Exception as e:
                    print(f"關閉發送器時出錯: {e}")

                global_sender = None

                QMessageBox.information(mainWindow, "共享記憶體", "共享記憶體已停止")
                ui.bnStartSharedMem.setEnabled(True)
                ui.bnStopSharedMem.setEnabled(False)
                ui.chkAutoShare.setEnabled(False)
                ui.bnManualShare.setEnabled(False)

                update_shared_memory_ui()
            else:
                QMessageBox.information(mainWindow, "共享記憶體", "共享記憶體未在運行")

        except Exception as e:
            QMessageBox.critical(mainWindow, "共享記憶體", f"停止失敗:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def toggle_auto_share():
        """切換自動分享模式"""
        global global_sender

        enabled = ui.chkAutoShare.isChecked()

        if enabled and global_sender is None:
            QMessageBox.warning(mainWindow, "自動分享", "請先啟動共享記憶體！")
            ui.chkAutoShare.setChecked(False)
            return

        if not isGrabbing:
            QMessageBox.warning(mainWindow, "自動分享", "請先開始取像！")
            ui.chkAutoShare.setChecked(False)
            return

        set_auto_share(enabled)

        if enabled:
            QMessageBox.information(mainWindow, "自動分享",
                "✅ 已啟用自動分享\n\n"
                "每一幀圖像都會自動發送到共享記憶體\n"
                "接收端可實時接收圖像數據")
        else:
            QMessageBox.information(mainWindow, "自動分享",
                "⏸ 已停用自動分享\n\n"
                "可使用「手動分享」按鈕手動發送圖像")

    def manual_share_current_frame():
        """手動分享當前幀"""
        global global_sender, shared_trigger_count

        if not isGrabbing:
            QMessageBox.warning(mainWindow, "錯誤", "請先開始取像！")
            return

        if global_sender is None:
            QMessageBox.warning(mainWindow, "錯誤", "請先啟動共享記憶體！")
            return

        try:
            transfer_image_and_flip()
            count = getattr(global_sender, 'trigger_count', shared_trigger_count)
            QMessageBox.information(mainWindow, "手動分享",
                f"✅ 已發送圖像\n\n"
                f"觸發次數: {count}\n"
                f"接收端應已收到數據")

        except Exception as e:
            QMessageBox.critical(mainWindow, "手動分享", f"發送失敗:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def transfer_image_and_flip():
        """手動觸發：獲取當前幀，處理並共享"""
        global obj_cam_operation, global_sender, shared_trigger_count

        if not isGrabbing or obj_cam_operation.buf_save_image is None:
            raise Exception("相機未在取像或緩衝區為空")

        try:
            obj_cam_operation.buf_lock.acquire()
            st_info = obj_cam_operation.st_frame_info

            if st_info is None:
                raise Exception("幀信息為空")

            if st_info.enPixelType in (
                PixelType_Gvsp_RGB8_Packed,
                PixelType_Gvsp_BGR8_Packed
            ):
                frame_data = bytes(obj_cam_operation.buf_save_image[:st_info.nFrameLen])
                obj_cam_operation.buf_lock.release()
                image_rgb = Frame_to_rgb(
                    frame_data,
                    st_info.nWidth,
                    st_info.nHeight,
                    st_info.enPixelType
                )
                image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                raise StopIteration

            raw_data = np.ctypeslib.as_array(
                obj_cam_operation.buf_save_image,
                shape=(st_info.nHeight, st_info.nWidth)
            )
            image_bayer = raw_data.copy()
            obj_cam_operation.buf_lock.release()

            if st_info.enPixelType == PixelType_Gvsp_BayerRG8:
                image_bgr = cv2.cvtColor(image_bayer, cv2.COLOR_BAYER_RG2BGR)
            elif st_info.enPixelType == PixelType_Gvsp_BayerGR8:
                image_bgr = cv2.cvtColor(image_bayer, cv2.COLOR_BAYER_GR2BGR)
            elif st_info.enPixelType == PixelType_Gvsp_BayerGB8:
                image_bgr = cv2.cvtColor(image_bayer, cv2.COLOR_BAYER_GB2BGR)
            elif st_info.enPixelType == PixelType_Gvsp_BayerBG8:
                image_bgr = cv2.cvtColor(image_bayer, cv2.COLOR_BAYER_BG2BGR)
            elif st_info.enPixelType == PixelType_Gvsp_Mono8:
                image_bgr = cv2.cvtColor(image_bayer, cv2.COLOR_GRAY2BGR)
            else:
                raise Exception(f"不支援的像素格式: {st_info.enPixelType}")

        except StopIteration:
            pass
        except Exception as e:
            if obj_cam_operation.buf_lock.locked():
                obj_cam_operation.buf_lock.release()
            raise e

        shared_trigger_count += 1
        global_sender.send_image(image_bgr, shared_trigger_count)

        if hasattr(global_sender, 'trigger_count'):
            global_sender.trigger_count = shared_trigger_count

        print(f"[手動分享] 已發送圖像，觸發次數: {shared_trigger_count}")

    def open_device():
        global deviceList, nSelCamIndex, obj_cam_operation, isOpen
        global global_sender, shared_trigger_count

        if isOpen:
            QMessageBox.warning(mainWindow, "Error", 'Camera is Running!', QMessageBox.Ok)
            return MV_E_CALLORDER
        nSelCamIndex = ui.ComboDevices.currentIndex()
        if nSelCamIndex < 0:
            QMessageBox.warning(mainWindow, "Error", 'Please select a camera!', QMessageBox.Ok)
            return MV_E_CALLORDER
        obj_cam_operation = CameraOperation(cam, deviceList, nSelCamIndex)
        ret = obj_cam_operation.Open_device()
        if 0 != ret:
            strError = "Open device failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
            isOpen = False
        else:
            set_continue_mode()
            get_param()
            isOpen = True
            enable_controls()

    def start_grabbing():
        global obj_cam_operation, isGrabbing, signals
        get_ai_parameters()
        try:
            top_percent = int(ui.edtTopLinePercent.text())
            bottom_percent = int(ui.edtBottomLinePercent.text())
            if 0 <= top_percent < bottom_percent <= 100:
                set_boundary_line_positions(top_percent / 100.0, bottom_percent / 100.0)
        except Exception as e:
            print(f"[Boundary Params] Failed to sync from UI, using current values: {e}")
        set_param()
        ret = obj_cam_operation.Start_grabbing(signals)
        if ret != 0:
            strError = "Start grabbing failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
        else:
            isGrabbing = True
            enable_controls()

    def stop_grabbing():
        global obj_cam_operation, isGrabbing
        ret = obj_cam_operation.Stop_grabbing()
        if ret != 0:
            strError = "Stop grabbing failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
        else:
            isGrabbing = False
            enable_controls()

    def close_device():
        global isOpen, isGrabbing, obj_cam_operation, global_sender
        if isGrabbing:
            stop_grabbing()
        if isOpen:
            obj_cam_operation.Close_device()
            isOpen = False
        if global_sender is not None:
            global_sender.close()
        isGrabbing = False
        enable_controls()

    def set_continue_mode():
        ret = obj_cam_operation.Set_trigger_mode(False)
        if ret == 0:
            ui.radioContinueMode.setChecked(True)
            ui.radioTriggerMode.setChecked(False)
            ui.bnSoftwareTrigger.setEnabled(False)

    def set_software_trigger_mode():
        ret = obj_cam_operation.Set_trigger_mode(True)
        if ret == 0:
            ui.radioContinueMode.setChecked(False)
            ui.radioTriggerMode.setChecked(True)
            ui.bnSoftwareTrigger.setEnabled(isGrabbing)

    def trigger_once():
        ret = obj_cam_operation.Trigger_once()
        if ret != 0:
            QMessageBox.warning(mainWindow, "Error", "TriggerSoftware failed", QMessageBox.Ok)

    def save_bmp():
        ret = obj_cam_operation.Save_Bmp()
        if ret != MV_OK:
            QMessageBox.warning(mainWindow, "Error", "Save BMP failed", QMessageBox.Ok)

    def get_param():
        ret = obj_cam_operation.Get_parameter()
        if ret == 0:
            ui.edtExposureTime.setText(f"{obj_cam_operation.exposure_time:.2f}")
            ui.edtGain.setText(f"{obj_cam_operation.gain:.2f}")
            ui.edtFrameRate.setText(f"{obj_cam_operation.frame_rate:.2f}")

    def set_param():
        ret = obj_cam_operation.Set_parameter(
            ui.edtFrameRate.text(), ui.edtExposureTime.text(), ui.edtGain.text())
        return ret

    def select_save_path():
        """選擇圖片儲存路徑"""
        from CamOperation_class import set_image_save_path

        path = QFileDialog.getExistingDirectory(mainWindow, "選擇圖片儲存資料夾", "")
        if path:
            set_image_save_path(path)
            ui.lblSavePath.setText(path)
            ui.lblSavePath.setStyleSheet("color: green; font-size: 9px; word-wrap: break-word;")
            QMessageBox.information(mainWindow, "路徑設定", f"圖片儲存路徑已設定為：\n{path}")

    def toggle_image_save():
        """切換圖片儲存功能"""
        from CamOperation_class import set_image_save_enabled, get_image_save_settings

        enabled, path = get_image_save_settings()

        if ui.chkImageSaveEnabled.isChecked():
            if not path:
                QMessageBox.warning(mainWindow, "警告", "請先選擇儲存路徑！")
                ui.chkImageSaveEnabled.setChecked(False)
                return

            set_image_save_enabled(True)
            ui.lblImageSaveStatus.setText("儲存: 啟用")
            ui.lblImageSaveStatus.setStyleSheet("color: green; font-weight: bold; font-size: 10px;")
            QMessageBox.information(
                mainWindow,
                "圖片儲存已啟用",
                f"圖片將自動儲存至：\n{path}\n\n"
                "檔案將按日期分類（格式：YYYYMMDD/image_YYYYMMDD_HHMMSS_mmm.jpg）"
            )
        else:
            set_image_save_enabled(False)
            ui.lblImageSaveStatus.setText("儲存: 停用")
            ui.lblImageSaveStatus.setStyleSheet("color: red; font-weight: bold; font-size: 10px;")

    def enable_controls():
        ui.groupGrab.setEnabled(isOpen)
        ui.groupParam.setEnabled(isOpen)
        ui.bnOpen.setEnabled(not isOpen)
        ui.bnClose.setEnabled(isOpen)
        ui.bnStart.setEnabled(isOpen and (not isGrabbing))
        ui.bnStop.setEnabled(isOpen and isGrabbing)
        ui.bnSoftwareTrigger.setEnabled(isGrabbing and ui.radioTriggerMode.isChecked())
        ui.bnSaveImage.setEnabled(isOpen and isGrabbing)
        ui.bnManualShare.setEnabled(isOpen and isGrabbing and global_sender is not None)

        if global_sender is None:
            ui.chkAutoShare.setEnabled(False)
            ui.chkAutoShare.setChecked(False)
        elif not isGrabbing:
            if ui.chkAutoShare.isChecked():
                ui.chkAutoShare.setChecked(False)
                set_auto_share(False)

    def update_display(image_array, display_label):
        """將 numpy array 轉換為 QPixmap 並顯示在 QLabel 上"""
        try:
            height, width, channel = image_array.shape
            bytes_per_line = 3 * width
            image_copy = np.ascontiguousarray(image_array)
            q_image = QImage(image_copy.data, width, height, bytes_per_line,
                             QImage.Format_RGB888).copy()
            q_image = q_image.rgbSwapped()  # BGR → RGB
            pixmap = QPixmap.fromImage(q_image)
            display_label.setPixmap(pixmap.scaled(
                display_label.size(),
                aspectRatioMode=Qt.KeepAspectRatio,
                transformMode=Qt.SmoothTransformation))
        except Exception as e:
            print(f"Error updating display: {e}")

    def update_original_display(image_array):
        if ui.originalDisplayLabel.isVisible():
            update_display(image_array, ui.originalDisplayLabel)

    def update_processed_display(image_array):
        if ui.processedDisplayLabel.isVisible():
            update_display(image_array, ui.processedDisplayLabel)

    def update_detection_text(result_string):
        ui.detectionResultText.setText(result_string)

    # -----------------------------------------------------------------------
    # UI SETUP
    # -----------------------------------------------------------------------
    app = QApplication(sys.argv)
    mainWindow = QMainWindow()
    ui = Ui_MainWindow()
    ui.setupUi(mainWindow)
    device_suffix = " [CPU]"
    try:
        import torch
        if ai_model is not None:
            _default_path = str(DEFAULT_MODEL_PATH).lower()
            is_onnx_model = _default_path.endswith('.onnx')
            is_engine_model = _default_path.endswith('.engine')
            model_device = "cpu"
            if is_engine_model:
                gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "TensorRT GPU"
                device_suffix = f" [TRT: {gpu_name}]"
            elif is_onnx_model and torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                device_suffix = f" [GPU: {gpu_name}]"
            else:
                if hasattr(ai_model, 'device') and ai_model.device is not None:
                    model_device = str(ai_model.device)
                elif hasattr(ai_model, 'model') and hasattr(ai_model.model, 'parameters'):
                    model_device = str(next(ai_model.model.parameters()).device)

                if "cuda" in model_device.lower():
                    gpu_name = torch.cuda.get_device_name(model_device)
                    device_suffix = f" [GPU: {gpu_name}]"
    except Exception:
        pass
    mainWindow.setWindowTitle(f"工業相機 AI 檢測應用 V1.5.3{device_suffix}")

    # 1. 原始影像顯示標籤
    ui.originalDisplayLabel = QLabel(ui.widgetDisplay)
    ui.originalDisplayLabel.setObjectName("originalDisplayLabel")
    ui.originalDisplayLabel.setText("相機影像將顯示於此")
    ui.originalDisplayLabel.setAlignment(Qt.AlignCenter)
    display_layout = QVBoxLayout(ui.widgetDisplay)
    display_layout.addWidget(ui.originalDisplayLabel)

    # 2. 分頁架構
    original_widget = mainWindow.centralWidget()
    ui.tabs = tabs = QTabWidget()
    tabs.addTab(original_widget, "相機控制")

    tcp_widget = QWidget()
    main_tcp_layout = QHBoxLayout(tcp_widget)

    # === 左側：辨識結果顯示區 ===
    left_panel = QWidget()
    left_layout = QVBoxLayout(left_panel)
    left_layout.setContentsMargins(5, 5, 5, 5)

    ui.detectionDisplayGroup = detection_display_group = QGroupBox("模型辨識結果")
    detection_display_layout = QVBoxLayout()

    ui.processedDisplayLabel = QLabel()
    ui.processedDisplayLabel.setObjectName("processedDisplayLabel")
    ui.processedDisplayLabel.setText("AI 辨識影像將顯示於此")
    ui.processedDisplayLabel.setAlignment(Qt.AlignCenter)
    ui.processedDisplayLabel.setMinimumSize(400, 300)
    ui.processedDisplayLabel.setStyleSheet(
        "background-color: #1a1a2e; border: 2px solid #16213e; border-radius: 5px;")
    detection_display_layout.addWidget(ui.processedDisplayLabel, 1)

    ui.detectionResultText = QTextEdit()
    ui.detectionResultText.setObjectName("detectionResultText")
    ui.detectionResultText.setReadOnly(True)
    ui.detectionResultText.setText("辨識結果文字...")
    ui.detectionResultText.setMaximumHeight(120)
    ui.detectionResultText.setStyleSheet(
        "background-color: #0f0f23; color: #00ff88; font-family: Consolas, monospace;")
    detection_display_layout.addWidget(ui.detectionResultText)

    detection_display_group.setLayout(detection_display_layout)
    left_layout.addWidget(detection_display_group)

    # === 右側：可捲動控制面板 ===
    right_panel = QWidget()
    right_layout = QVBoxLayout(right_panel)
    right_layout.setContentsMargins(5, 5, 5, 5)

    scroll_area = QScrollArea()
    scroll_area.setWidgetResizable(True)
    scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll_area.setStyleSheet("QScrollArea { border: none; }")

    control_container = QWidget()
    control_layout = QVBoxLayout(control_container)
    control_layout.setSpacing(10)

    # --- AI 檢測參數 ---
    ui.aiParamGroup = ai_param_group = QGroupBox("AI 檢測參數設定")
    ai_param_layout = QVBoxLayout()

    conf_layout = QHBoxLayout()
    ui.lblConfThres = QLabel("信心指數:")
    conf_layout.addWidget(ui.lblConfThres)
    ui.edtConfThres = QLineEdit(str(ai_conf_thres))
    ui.edtConfThres.setMaximumWidth(60)
    conf_layout.addWidget(ui.edtConfThres)
    conf_layout.addStretch()
    ai_param_layout.addLayout(conf_layout)

    imgsz_layout = QHBoxLayout()
    ui.lblImgSize = QLabel("影像大小:")
    imgsz_layout.addWidget(ui.lblImgSize)
    ui.edtImgSize = QLineEdit(str(ai_imgsz))
    ui.edtImgSize.setMaximumWidth(60)
    imgsz_layout.addWidget(ui.edtImgSize)
    imgsz_layout.addStretch()
    ai_param_layout.addLayout(imgsz_layout)

    ai_btn_layout = QHBoxLayout()
    ui.bnUpdateAIParams = QPushButton("更新")
    ui.bnResetAIParams = QPushButton("重設")
    ai_btn_layout.addWidget(ui.bnUpdateAIParams)
    ai_btn_layout.addWidget(ui.bnResetAIParams)
    ai_param_layout.addLayout(ai_btn_layout)

    ui.lblCurrentParams = QLabel(f"信心: {ai_conf_thres}, 大小: {ai_imgsz}")
    ui.lblCurrentParams.setStyleSheet("color: blue; font-size: 10px;")
    ai_param_layout.addWidget(ui.lblCurrentParams)

    ai_param_group.setLayout(ai_param_layout)
    control_layout.addWidget(ai_param_group)

    # --- 邊界線過濾 ---
    ui.boundaryGroup = boundary_group = QGroupBox("邊界線過濾設定")
    boundary_layout = QVBoxLayout()

    ui.chkBoundaryFilterEnabled = QCheckBox("啟用邊界線過濾")
    ui.chkBoundaryFilterEnabled.setChecked(True)
    ui.chkBoundaryFilterEnabled.setStyleSheet("font-weight: bold;")
    boundary_layout.addWidget(ui.chkBoundaryFilterEnabled)

    top_line_layout = QHBoxLayout()
    ui.lblTopLine = QLabel("上線:")
    top_line_layout.addWidget(ui.lblTopLine)
    ui.sliderTopLine = QSlider(Qt.Horizontal)
    ui.sliderTopLine.setMinimum(0)
    ui.sliderTopLine.setMaximum(100)
    ui.sliderTopLine.setValue(25)
    top_line_layout.addWidget(ui.sliderTopLine)
    ui.edtTopLinePercent = QLineEdit("25")
    ui.edtTopLinePercent.setMaximumWidth(40)
    top_line_layout.addWidget(ui.edtTopLinePercent)
    top_line_layout.addWidget(QLabel("%"))
    ui.lblTopLineColor = QLabel("■")
    ui.lblTopLineColor.setStyleSheet("color: yellow; font-weight: bold;")
    top_line_layout.addWidget(ui.lblTopLineColor)
    boundary_layout.addLayout(top_line_layout)

    bottom_line_layout = QHBoxLayout()
    ui.lblBottomLine = QLabel("下線:")
    bottom_line_layout.addWidget(ui.lblBottomLine)
    ui.sliderBottomLine = QSlider(Qt.Horizontal)
    ui.sliderBottomLine.setMinimum(0)
    ui.sliderBottomLine.setMaximum(100)
    ui.sliderBottomLine.setValue(75)
    bottom_line_layout.addWidget(ui.sliderBottomLine)
    ui.edtBottomLinePercent = QLineEdit("75")
    ui.edtBottomLinePercent.setMaximumWidth(40)
    bottom_line_layout.addWidget(ui.edtBottomLinePercent)
    bottom_line_layout.addWidget(QLabel("%"))
    ui.lblBottomLineColor = QLabel("■")
    ui.lblBottomLineColor.setStyleSheet("color: cyan; font-weight: bold;")
    bottom_line_layout.addWidget(ui.lblBottomLineColor)
    boundary_layout.addLayout(bottom_line_layout)

    boundary_btn_layout = QHBoxLayout()
    ui.bnApplyBoundaryLines = QPushButton("套用")
    ui.bnResetBoundaryLines = QPushButton("重設")
    boundary_btn_layout.addWidget(ui.bnApplyBoundaryLines)
    boundary_btn_layout.addWidget(ui.bnResetBoundaryLines)
    boundary_layout.addLayout(boundary_btn_layout)

    ui.lblBoundaryStatus = QLabel("上線 25%, 下線 75%")
    ui.lblBoundaryStatus.setStyleSheet("color: blue; font-size: 10px;")
    boundary_layout.addWidget(ui.lblBoundaryStatus)

    boundary_group.setLayout(boundary_layout)
    control_layout.addWidget(boundary_group)

    # --- TCP 伺服器 ---
    ui.tcpControlGroup = tcp_control_group = QGroupBox("TCP 伺服器控制")
    tcp_control_layout = QVBoxLayout()

    host_layout = QHBoxLayout()
    ui.lblTcpHost = QLabel("主機:")
    host_layout.addWidget(ui.lblTcpHost)
    ui.edtTcpHost = QLineEdit("192.168.1.3")
    host_layout.addWidget(ui.edtTcpHost)
    tcp_control_layout.addLayout(host_layout)

    port_layout = QHBoxLayout()
    ui.lblTcpPort = QLabel("埠號:")
    port_layout.addWidget(ui.lblTcpPort)
    ui.edtTcpPort = QLineEdit("8888")
    port_layout.addWidget(ui.edtTcpPort)
    tcp_control_layout.addLayout(port_layout)

    tcp_btn_layout = QHBoxLayout()
    ui.bnStartTCP = QPushButton("啟動")
    ui.bnStopTCP = QPushButton("停止")
    ui.bnStopTCP.setEnabled(False)
    tcp_btn_layout.addWidget(ui.bnStartTCP)
    tcp_btn_layout.addWidget(ui.bnStopTCP)
    tcp_control_layout.addLayout(tcp_btn_layout)

    ui.lblTcpStatus = QLabel("TCP: 未連接")
    ui.lblTcpStatus.setStyleSheet("color: red; font-weight: bold; font-size: 11px;")
    tcp_control_layout.addWidget(ui.lblTcpStatus)

    tcp_control_group.setLayout(tcp_control_layout)
    control_layout.addWidget(tcp_control_group)

    # --- 共享記憶體 ---
    ui.sharedMemGroup = shared_mem_group = QGroupBox("共享記憶體")
    shared_mem_layout = QVBoxLayout()

    host_conn_layout = QHBoxLayout()
    ui.lblShmIp = QLabel("IP:")
    host_conn_layout.addWidget(ui.lblShmIp)
    ui.edtSharedMemHost = QLineEdit("127.0.0.1")
    host_conn_layout.addWidget(ui.edtSharedMemHost)
    shared_mem_layout.addLayout(host_conn_layout)

    port_conn_layout = QHBoxLayout()
    ui.lblShmPort = QLabel("埠號:")
    port_conn_layout.addWidget(ui.lblShmPort)
    ui.edtSharedMemPort = QLineEdit("9999")
    port_conn_layout.addWidget(ui.edtSharedMemPort)
    shared_mem_layout.addLayout(port_conn_layout)

    shared_btn_layout = QHBoxLayout()
    ui.bnStartSharedMem = QPushButton("啟動")
    ui.bnStopSharedMem = QPushButton("停止")
    ui.bnStopSharedMem.setEnabled(False)
    shared_btn_layout.addWidget(ui.bnStartSharedMem)
    shared_btn_layout.addWidget(ui.bnStopSharedMem)
    shared_mem_layout.addLayout(shared_btn_layout)

    ui.bnManualShare = QPushButton("手動分享")
    ui.bnManualShare.setEnabled(False)
    shared_mem_layout.addWidget(ui.bnManualShare)

    ui.chkAutoShare = QCheckBox("自動分享")
    ui.chkAutoShare.setChecked(False)
    ui.chkAutoShare.setEnabled(False)
    shared_mem_layout.addWidget(ui.chkAutoShare)

    ui.lblSharedMemStatus = QLabel("未啟動")
    ui.lblSharedMemStatus.setStyleSheet("color: red; font-size: 10px;")
    shared_mem_layout.addWidget(ui.lblSharedMemStatus)

    shared_mem_group.setLayout(shared_mem_layout)
    control_layout.addWidget(shared_mem_group)

    # --- 圖片儲存 ---
    ui.imageSaveGroup = image_save_group = QGroupBox("圖片儲存設定")
    image_save_layout = QVBoxLayout()

    ui.chkImageSaveEnabled = QCheckBox("啟用圖片儲存")
    ui.chkImageSaveEnabled.setChecked(False)
    image_save_layout.addWidget(ui.chkImageSaveEnabled)

    ui.bnSelectSavePath = QPushButton("選擇路徑")
    image_save_layout.addWidget(ui.bnSelectSavePath)

    ui.lblSavePath = QLabel("未設定路徑")
    ui.lblSavePath.setStyleSheet("color: gray; font-size: 9px; word-wrap: break-word;")
    ui.lblSavePath.setWordWrap(True)
    image_save_layout.addWidget(ui.lblSavePath)

    ui.lblImageSaveStatus = QLabel("儲存: 停用")
    ui.lblImageSaveStatus.setStyleSheet("color: red; font-weight: bold; font-size: 10px;")
    image_save_layout.addWidget(ui.lblImageSaveStatus)

    image_save_group.setLayout(image_save_layout)
    control_layout.addWidget(image_save_group)

    control_layout.addStretch()

    scroll_area.setWidget(control_container)
    right_layout.addWidget(scroll_area)

    # QSplitter 70:30
    splitter = QSplitter(Qt.Horizontal)
    splitter.addWidget(left_panel)
    splitter.addWidget(right_panel)
    splitter.setSizes([700, 300])
    splitter.setCollapsible(0, False)
    splitter.setCollapsible(1, False)

    main_tcp_layout.addWidget(splitter)
    tabs.addTab(tcp_widget, "TCP 控制與辨識結果")
    mainWindow.setCentralWidget(tabs)

    # -----------------------------------------------------------------------
    # 多語系切換
    # -----------------------------------------------------------------------
    UI_TRANSLATIONS = {
        "window_title":             ("工業相機 AI 檢測應用 V1.5.3", "Industrial Camera AI Detection App V1.5.3"),
        "tab_camera":               ("相機控制", "Camera Control"),
        "tab_tcp":                  ("TCP 控制與辨識結果", "TCP Control & Detection"),
        "groupInit":                ("初始化,(500GCSS)169.254.93.23", "Init,(500GCSS)169.254.93.23"),
        "bnEnum":                   ("查找設備", "Find Devices"),
        "bnOpen":                   ("打開設備", "Open Device"),
        "bnClose":                  ("關閉設備", "Close Device"),
        "bnLoadModel":              ("載入模型", "Load Model"),
        "groupGrab":                ("採集", "Acquisition"),
        "radioContinueMode":        ("連續模式", "Continuous Mode"),
        "radioTriggerMode":         ("觸發模式", "Trigger Mode"),
        "bnStart":                  ("開始採集", "Start Grabbing"),
        "bnStop":                   ("停止採集", "Stop Grabbing"),
        "bnSoftwareTrigger":        ("軟觸發一次", "Software Trigger"),
        "bnSaveImage":              ("保存影像", "Save Image"),
        "groupParam":               ("參數", "Parameters"),
        "label_4":                  ("曝光", "Exposure"),
        "label_5":                  ("增益", "Gain"),
        "label_6":                  ("幀率", "Frame Rate"),
        "bnGetParam":               ("獲取參數", "Get Param"),
        "bnSetParam":               ("設定參數", "Set Param"),
        "detectionDisplayGroup":    ("模型辨識結果", "Model Detection Result"),
        "aiParamGroup":             ("AI 檢測參數設定", "AI Detection Parameters"),
        "lblConfThres":             ("信心指數:", "Confidence:"),
        "lblImgSize":               ("影像大小:", "Image Size:"),
        "bnUpdateAIParams":         ("更新", "Update"),
        "bnResetAIParams":          ("重設", "Reset"),
        "boundaryGroup":            ("邊界線過濾設定", "Boundary Line Filter"),
        "chkBoundaryFilterEnabled": ("啟用邊界線過濾", "Enable Boundary Filter"),
        "lblTopLine":               ("上線:", "Top:"),
        "lblBottomLine":            ("下線:", "Bottom:"),
        "bnApplyBoundaryLines":     ("套用", "Apply"),
        "bnResetBoundaryLines":     ("重設", "Reset"),
        "tcpControlGroup":          ("TCP 伺服器控制", "TCP Server Control"),
        "lblTcpHost":               ("主機:", "Host:"),
        "lblTcpPort":               ("埠號:", "Port:"),
        "bnStartTCP":               ("啟動", "Start"),
        "bnStopTCP":                ("停止", "Stop"),
        "sharedMemGroup":           ("共享記憶體", "Shared Memory"),
        "lblShmIp":                 ("IP:", "IP:"),
        "lblShmPort":               ("埠號:", "Port:"),
        "bnStartSharedMem":         ("啟動", "Start"),
        "bnStopSharedMem":          ("停止", "Stop"),
        "bnManualShare":            ("手動分享", "Manual Share"),
        "chkAutoShare":             ("自動分享", "Auto Share"),
        "imageSaveGroup":           ("圖片儲存設定", "Image Save Settings"),
        "chkImageSaveEnabled":      ("啟用圖片儲存", "Enable Image Save"),
        "bnSelectSavePath":         ("選擇路徑", "Select Path"),
    }

    def _set_widget_text(widget, text):
        if hasattr(widget, "setTitle") and isinstance(widget, QGroupBox):
            widget.setTitle(text)
        else:
            widget.setText(text)

    ui.current_lang = 0

    def apply_language(lang_index):
        ui.current_lang = lang_index
        mainWindow.setWindowTitle(UI_TRANSLATIONS["window_title"][lang_index])
        tabs.setTabText(0, UI_TRANSLATIONS["tab_camera"][lang_index])
        tabs.setTabText(1, UI_TRANSLATIONS["tab_tcp"][lang_index])
        skip_keys = {"window_title", "tab_camera", "tab_tcp"}
        for key, texts in UI_TRANSLATIONS.items():
            if key in skip_keys:
                continue
            widget = getattr(ui, key, None)
            if widget is not None:
                _set_widget_text(widget, texts[lang_index])
        ui.bnLangToggle.setText("🌐 中文" if lang_index == 1 else "🌐 EN")

    def toggle_language():
        apply_language(1 - ui.current_lang)

    ui.bnLangToggle = QPushButton("🌐 EN")
    ui.bnLangToggle.setToolTip("切換語言 / Switch Language")
    ui.bnLangToggle.setCursor(Qt.PointingHandCursor)
    ui.bnLangToggle.setFixedHeight(28)
    ui.bnLangToggle.setStyleSheet("QPushButton { padding: 2px 10px; font-weight: bold; }")
    ui.bnLangToggle.clicked.connect(toggle_language)
    tabs.setCornerWidget(ui.bnLangToggle, Qt.TopRightCorner)

    # -----------------------------------------------------------------------
    # 邊界線事件函數
    # -----------------------------------------------------------------------
    def update_top_line_from_slider():
        ui.edtTopLinePercent.setText(str(ui.sliderTopLine.value()))

    def update_bottom_line_from_slider():
        ui.edtBottomLinePercent.setText(str(ui.sliderBottomLine.value()))

    def update_top_line_from_text():
        try:
            value = max(0, min(100, int(ui.edtTopLinePercent.text())))
            ui.sliderTopLine.setValue(value)
        except ValueError:
            pass

    def update_bottom_line_from_text():
        try:
            value = max(0, min(100, int(ui.edtBottomLinePercent.text())))
            ui.sliderBottomLine.setValue(value)
        except ValueError:
            pass

    def apply_boundary_lines():
        try:
            top_percent = int(ui.edtTopLinePercent.text())
            bottom_percent = int(ui.edtBottomLinePercent.text())

            if not (0 <= top_percent <= 100) or not (0 <= bottom_percent <= 100):
                QMessageBox.warning(mainWindow, "參數錯誤", "邊界線位置必須介於 0 到 100 之間！")
                return

            if top_percent >= bottom_percent:
                QMessageBox.warning(mainWindow, "參數錯誤", "上邊界線位置必須小於下邊界線位置！")
                return

            set_boundary_line_positions(top_percent / 100.0, bottom_percent / 100.0)
            ui.lblBoundaryStatus.setText(f"目前邊界線: 上線 {top_percent}%, 下線 {bottom_percent}%")
            QMessageBox.information(mainWindow, "邊界線設定",
                f"邊界線已更新：\n上邊界線: {top_percent}%\n下邊界線: {bottom_percent}%")

        except ValueError:
            QMessageBox.warning(mainWindow, "參數錯誤", "請輸入有效的數值！")

    def reset_boundary_lines():
        ui.sliderTopLine.setValue(25)
        ui.sliderBottomLine.setValue(75)
        ui.edtTopLinePercent.setText("25")
        ui.edtBottomLinePercent.setText("75")
        set_boundary_line_positions(0.25, 0.75)
        ui.lblBoundaryStatus.setText("目前邊界線: 上線 25%, 下線 75%")
        QMessageBox.information(mainWindow, "邊界線設定",
            "邊界線已重設為預設值：\n上邊界線: 25%\n下邊界線: 75%")

    def toggle_boundary_filter():
        enabled = ui.chkBoundaryFilterEnabled.isChecked()
        set_boundary_filter_enabled(enabled)
        ui.sliderTopLine.setEnabled(enabled)
        ui.sliderBottomLine.setEnabled(enabled)
        ui.edtTopLinePercent.setEnabled(enabled)
        ui.edtBottomLinePercent.setEnabled(enabled)
        ui.bnApplyBoundaryLines.setEnabled(enabled)
        ui.bnResetBoundaryLines.setEnabled(enabled)

        if enabled:
            QMessageBox.information(mainWindow, "邊界線過濾",
                "✅ 已啟用邊界線過濾\n\n只有觸碰到邊界線的辨識結果才會傳送給 TCP/IP")
        else:
            QMessageBox.information(mainWindow, "邊界線過濾",
                "⏸ 已停用邊界線過濾\n\n所有辨識結果都會傳送給 TCP/IP")

    # -----------------------------------------------------------------------
    # 訊號 / 按鈕連接
    # -----------------------------------------------------------------------
    ui.bnEnum.clicked.connect(enum_devices)
    ui.bnOpen.clicked.connect(open_device)
    ui.bnClose.clicked.connect(close_device)
    ui.bnStart.clicked.connect(start_grabbing)
    ui.bnStop.clicked.connect(stop_grabbing)
    ui.bnSoftwareTrigger.clicked.connect(trigger_once)
    ui.radioTriggerMode.clicked.connect(set_software_trigger_mode)
    ui.radioContinueMode.clicked.connect(set_continue_mode)
    ui.bnGetParam.clicked.connect(get_param)
    ui.bnSetParam.clicked.connect(set_param)
    ui.bnSaveImage.clicked.connect(save_bmp)
    ui.bnLoadModel.clicked.connect(load_ai_model)
    ui.bnStartTCP.clicked.connect(start_tcp_server_func)
    ui.bnStopTCP.clicked.connect(stop_tcp_server_func)
    ui.bnUpdateAIParams.clicked.connect(update_ai_parameters)
    ui.bnResetAIParams.clicked.connect(reset_ai_parameters)

    ui.sliderTopLine.valueChanged.connect(update_top_line_from_slider)
    ui.sliderBottomLine.valueChanged.connect(update_bottom_line_from_slider)
    ui.edtTopLinePercent.editingFinished.connect(update_top_line_from_text)
    ui.edtBottomLinePercent.editingFinished.connect(update_bottom_line_from_text)
    ui.bnApplyBoundaryLines.clicked.connect(apply_boundary_lines)
    ui.bnResetBoundaryLines.clicked.connect(reset_boundary_lines)
    ui.chkBoundaryFilterEnabled.stateChanged.connect(toggle_boundary_filter)

    signals.original_image_ready.connect(update_original_display)
    signals.processed_image_ready.connect(update_processed_display)
    signals.detection_results_ready.connect(update_detection_text)

    ui.bnStartSharedMem.clicked.connect(start_shared_memory)
    ui.bnStopSharedMem.clicked.connect(stop_shared_memory)
    ui.bnManualShare.clicked.connect(manual_share_current_frame)
    ui.chkAutoShare.stateChanged.connect(toggle_auto_share)
    ui.bnSelectSavePath.clicked.connect(select_save_path)
    ui.chkImageSaveEnabled.stateChanged.connect(toggle_image_save)

    shared_mem_timer = QTimer()
    shared_mem_timer.timeout.connect(update_shared_memory_ui)
    shared_mem_timer.start(1000)

    # -----------------------------------------------------------------------
    # 顯示視窗，設置 AI 參數函數
    # -----------------------------------------------------------------------
    mainWindow.show()
    set_ai_parameters_func(get_ai_parameters)

    # -----------------------------------------------------------------------
    # 自動初始化
    # -----------------------------------------------------------------------
    def auto_initialize():
        global deviceList, nSelCamIndex, obj_cam_operation, isOpen, isGrabbing

        print("=" * 50)
        print("正在執行自動初始化...")
        print("=" * 50)

        print("[步驟 1/4] 正在搜尋設備...")
        deviceList = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, deviceList)

        if ret != 0:
            print(f"[錯誤] 設備枚舉失敗! 錯誤碼: {ToHexStr(ret)}")
            QMessageBox.warning(mainWindow, "自動初始化失敗",
                f"設備枚舉失敗!\n錯誤碼: {ToHexStr(ret)}", QMessageBox.Ok)
            return False

        if deviceList.nDeviceNum == 0:
            print("[錯誤] 未找到任何設備!")
            QMessageBox.warning(mainWindow, "自動初始化失敗",
                "未找到任何相機設備!\n請確認相機已正確連接。", QMessageBox.Ok)
            return False

        print(f"[成功] 找到 {deviceList.nDeviceNum} 個設備")

        devList = []
        for i in range(0, deviceList.nDeviceNum):
            mvcc_dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            if mvcc_dev_info.nTLayerType == MV_GIGE_DEVICE:
                chUserDefinedName = ""
                for per in mvcc_dev_info.SpecialInfo.stGigEInfo.chUserDefinedName:
                    if 0 == per:
                        break
                    chUserDefinedName += chr(per)
                chModelName = ""
                for per in mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName:
                    if 0 == per:
                        break
                    chModelName += chr(per)
                nip1 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0xff000000) >> 24)
                nip2 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x00ff0000) >> 16)
                nip3 = ((mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x0000ff00) >> 8)
                nip4 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x000000ff)
                devList.append(
                    f"[{i}]GigE: {chUserDefinedName} {chModelName}({nip1}.{nip2}.{nip3}.{nip4})")
            elif mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
                chUserDefinedName = ""
                for per in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chUserDefinedName:
                    if per == 0:
                        break
                    chUserDefinedName += chr(per)
                chModelName = ""
                for per in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName:
                    if 0 == per:
                        break
                    chModelName += chr(per)
                strSerialNumber = ""
                for per in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chSerialNumber:
                    if per == 0:
                        break
                    strSerialNumber += chr(per)
                devList.append(f"[{i}]USB: {chUserDefinedName} {chModelName}({strSerialNumber})")

        ui.ComboDevices.clear()
        ui.ComboDevices.addItems(devList)
        ui.ComboDevices.setCurrentIndex(0)

        print("[步驟 2/4] 正在打開設備...")
        nSelCamIndex = 0
        obj_cam_operation = CameraOperation(cam, deviceList, nSelCamIndex)
        ret = obj_cam_operation.Open_device()

        if ret != 0:
            print(f"[錯誤] 設備打開失敗! 錯誤碼: {ToHexStr(ret)}")
            QMessageBox.warning(mainWindow, "自動初始化失敗",
                f"設備打開失敗!\n錯誤碼: {ToHexStr(ret)}", QMessageBox.Ok)
            isOpen = False
            return False

        isOpen = True
        print(f"[成功] 設備已打開: {devList[0]}")

        print("[步驟 3/4] 正在設置觸發模式...")
        ret = obj_cam_operation.Set_trigger_mode(True)
        if ret == 0:
            ui.radioContinueMode.setChecked(False)
            ui.radioTriggerMode.setChecked(True)
            print("[成功] 已設置為軟體觸發模式")
        else:
            print("[警告] 設置觸發模式失敗，保持預設模式")

        get_param()

        print("[步驟 4/4] 正在開始採集...")
        ret = obj_cam_operation.Start_grabbing(signals)

        if ret != 0:
            print(f"[錯誤] 開始採集失敗! 錯誤碼: {ToHexStr(ret)}")
            QMessageBox.warning(mainWindow, "自動初始化失敗",
                f"開始採集失敗!\n錯誤碼: {ToHexStr(ret)}", QMessageBox.Ok)
            return False

        isGrabbing = True
        print("[成功] 採集已開始")

        enable_controls()
        ui.bnSoftwareTrigger.setEnabled(True)

        print("=" * 50)
        print("自動初始化完成！")
        print(f"  - 設備: {devList[0]}")
        print("  - 模式: 軟體觸發模式")
        print("  - 狀態: 正在採集，等待觸發信號")
        print("=" * 50)

        return True

    auto_init_timer = QTimer()
    auto_init_timer.setSingleShot(True)
    auto_init_timer.timeout.connect(auto_initialize)
    auto_init_timer.start(500)

    def cleanup():
        print("Cleaning up resources...")
        try:
            stop_tcp_server()
        except Exception:
            pass
        try:
            stop_shared_memory()
        except Exception:
            pass
        try:
            close_device()
        except Exception:
            pass
        print("Cleanup finished.")

    app.aboutToQuit.connect(cleanup)

    sys.exit(app.exec_())
