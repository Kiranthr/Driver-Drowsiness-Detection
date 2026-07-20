import pygame
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALARM_PATH = os.path.join(BASE_DIR, "assets", "alarm.wav")

alarm_initialized = False
alarm_playing = False


def initialize_alarm():
    global alarm_initialized

    if not alarm_initialized:
        pygame.mixer.init()
        pygame.mixer.music.load(ALARM_PATH)
        alarm_initialized = True


def start_alarm():
    global alarm_playing

    print(">>> start_alarm() called")

    initialize_alarm()

    if not alarm_playing:
        pygame.mixer.music.play(-1)
        alarm_playing = True


def stop_alarm():
    global alarm_playing

    print(">>> stop_alarm() called")

    if alarm_playing:
        pygame.mixer.music.stop()
        alarm_playing = False