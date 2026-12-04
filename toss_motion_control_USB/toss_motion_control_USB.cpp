#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <ctype.h>
#include "pico/stdlib.h"
#include "hardware/sync.h"
#include "hardware/timer.h"
#include "hardware/gpio.h"

#if LIB_PICO_STDIO_USB
#include "pico/stdio_usb.h"
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

// ==========================================
// 1. HARDWARE CONSTANTS & PARAMETERS
// ==========================================
#define STEP_PIN 27  // To DSY-1200RS Pin 9 (PULSE+)
#define DIR_PIN  28  // To DSY-1200RS Pin 11 (SIGH+)

const float GEAR_RATIO = 10.0f;         // 10:1 Gearbox reduction
const float DEFAULT_ACCEL = 25.0f;      // Safe starting motor accel (rad/s^2)
const float MIN_ALLOWED_ACCEL = 1.0f;
const float MAX_ALLOWED_ACCEL = 500.0f;
const float RETURN_ACCEL = 25.0f;       // Gentle accel for the slow return leg

const float MAX_MOTOR_SPEED = 62.832f;  // 600 RPM -> 360 deg/s at the 10:1 arm
const float MAX_ARM_SPEED_DEG_S = (MAX_MOTOR_SPEED / GEAR_RATIO) * (180.0f / (float)M_PI);
const float RETURN_ARM_SPEED_DEG_S = 90.0f / 8.0f; // 11.25 deg/s gentle return

// Hard Software Limits: +/- 72 deg for test (change to 90.0f later)
const float MAX_ARM_ANGLE_DEG = 72.0f;
const float DEG_TO_RAD = (float)M_PI / 180.0f;
const float MAX_ARM_ANGLE_RAD = MAX_ARM_ANGLE_DEG * DEG_TO_RAD;

// DSY-1200RS Electronic Gear Denominator (P04.09 default = 10,000 pulses/rev)
const float PULSES_PER_REV = 10000.0f;
const float RAD_TO_PULSES  = PULSES_PER_REV / (2.0f * (float)M_PI); // ~1591.55 pulses/rad
const uint64_t PAUSE_US = 3000000;

// ==========================================
// 2. GLOBAL STATE VARIABLES
// ==========================================
volatile int32_t current_motor_pulses = 0;

enum class MotionState { Idle, CommandPending, MovingOut, Pausing, MovingBack };
volatile MotionState motion_state = MotionState::Idle;
volatile float pending_arm_angle = 0.0f;
volatile float outbound_accel = DEFAULT_ACCEL;
volatile float outbound_speed_deg_s = MAX_ARM_SPEED_DEG_S; // Uncapped up to 600 RPM

volatile bool outbound_completed = false;
volatile bool return_completed = false;
volatile uint64_t last_outbound_actual_us = 0;
volatile float last_outbound_planned_s = 0.0f;
volatile float last_outbound_peak_deg_s = 0.0f;

// Timer-owned trajectory state
int32_t move_sign = 1;
int32_t move_pulse_count = 0;
int32_t pulses_sent = 0;
float active_accel = DEFAULT_ACCEL;
float peak_vel = 0.0f;
float accel_time = 0.0f;
float accel_distance = 0.0f;
float total_move_time = 0.0f;
int64_t previous_step_offset_us = 0;
uint64_t outbound_start_us = 0;

char rx_buffer[32];
int rx_index = 0;
bool discard_rx_line = false;
bool last_was_cr = false;

// ==========================================
// 3. HARDWARE STEP OUTPUT
// ==========================================
inline void send_step_pulse() {
    gpio_put(STEP_PIN, 1);
    busy_wait_us_32(2);
    gpio_put(STEP_PIN, 0);
}

// ==========================================
// 4. MOTION CONTROL LOGIC (Absolute Target)
// ==========================================
bool start_new_move(float requested_arm_rad, float arm_speed_deg_s, float accel_rad_s2) {
    if (requested_arm_rad > MAX_ARM_ANGLE_RAD) {
        requested_arm_rad = MAX_ARM_ANGLE_RAD;
    } else if (requested_arm_rad < -MAX_ARM_ANGLE_RAD) {
        requested_arm_rad = -MAX_ARM_ANGLE_RAD;
    }

    int32_t target_motor_pulses = (int32_t)lroundf(requested_arm_rad * GEAR_RATIO * RAD_TO_PULSES);
    int32_t delta_pulses = target_motor_pulses - current_motor_pulses;
    if (delta_pulses == 0) {
        return false;
    }

    move_sign = (delta_pulses > 0) ? 1 : -1;
    move_pulse_count = delta_pulses * move_sign;
    float total_move_dist = (float)move_pulse_count / RAD_TO_PULSES;
    gpio_put(DIR_PIN, (move_sign > 0) ? 1 : 0);
    busy_wait_us_32(5);

    active_accel = accel_rad_s2;
    float motor_speed_limit = fminf(arm_speed_deg_s * DEG_TO_RAD * GEAR_RATIO, MAX_MOTOR_SPEED);
    peak_vel = fminf(sqrtf(total_move_dist * active_accel), motor_speed_limit);
    accel_time = peak_vel / active_accel;
    accel_distance = 0.5f * peak_vel * accel_time;
    float cruise_distance = fmaxf(0.0f, total_move_dist - 2.0f * accel_distance);
    total_move_time = 2.0f * accel_time + cruise_distance / peak_vel;

    pulses_sent = 0;
    previous_step_offset_us = 0;
    return true;
}

int64_t next_step_delay_us() {
    int32_t next_step = pulses_sent + 1;
    float distance = (float)next_step / RAD_TO_PULSES;
    float distance_left = (float)(move_pulse_count - next_step) / RAD_TO_PULSES;
    float step_time;
    if (distance <= accel_distance) {
        step_time = sqrtf(2.0f * distance / active_accel);
    } else if (distance_left <= accel_distance) {
        step_time = total_move_time - sqrtf(2.0f * distance_left / active_accel);
    } else {
        step_time = accel_time + (distance - accel_distance) / peak_vel;
    }

    int64_t step_offset_us = llroundf(step_time * 1000000.0f);
    int64_t interval_us = step_offset_us - previous_step_offset_us;
    previous_step_offset_us = step_offset_us;
    return interval_us;
}

// ==========================================
// 5. TIMER-SCHEDULED STEP OUTPUT
// ==========================================
int64_t motion_alarm_callback(alarm_id_t, void *) {
    switch (motion_state) {
        case MotionState::Idle:
            return 0;
        case MotionState::CommandPending:
            if (start_new_move(pending_arm_angle, outbound_speed_deg_s, outbound_accel)) {
                outbound_start_us = time_us_64();
                last_outbound_planned_s = total_move_time;
                last_outbound_peak_deg_s = (peak_vel / GEAR_RATIO) * (180.0f / (float)M_PI);
                motion_state = MotionState::MovingOut;
                return next_step_delay_us();
            }
            motion_state = MotionState::Idle;
            return 0;
        case MotionState::Pausing:
            if (start_new_move(0.0f, RETURN_ARM_SPEED_DEG_S, RETURN_ACCEL)) {
                motion_state = MotionState::MovingBack;
                return next_step_delay_us();
            }
            motion_state = MotionState::Idle;
            return 0;
        case MotionState::MovingOut:
        case MotionState::MovingBack:
            break;
    }

    uint64_t pulse_start_us = time_us_64();
    send_step_pulse();
    current_motor_pulses += move_sign;
    if (++pulses_sent == move_pulse_count) {
        if (motion_state == MotionState::MovingOut) {
            last_outbound_actual_us = time_us_64() - outbound_start_us;
            outbound_completed = true;
            motion_state = MotionState::Pausing;
            return PAUSE_US;
        }
        return_completed = true;
        motion_state = MotionState::Idle;
        return 0;
    }

    int64_t interval_us = next_step_delay_us();
    int64_t elapsed_us = (int64_t)(time_us_64() - pulse_start_us);
    // Keep at least 2 us LOW time between pulses for the driver optocoupler.
    return interval_us > elapsed_us + 2 ? interval_us - elapsed_us : 2;
}

// ==========================================
// 6. USB SERIAL TERMINAL INPUT (Non-Blocking)
// ==========================================
void print_banner() {
    printf("\r\n=== Goalie Arm Speed & Accel Test ===\r\n");
    printf("Move (deg):  type %.1f to %.1f (e.g. 45, -72)\r\n",
           -MAX_ARM_ANGLE_DEG, MAX_ARM_ANGLE_DEG);
    printf("Accel:       'a <rad/s^2>' (%.0f to %.0f, current: %.1f)\r\n",
           MIN_ALLOWED_ACCEL, MAX_ALLOWED_ACCEL, outbound_accel);
    printf("Max speed:   'v <deg/s>'   (5 to %.0f, current: %.1f)\r\n",
           MAX_ARM_SPEED_DEG_S, outbound_speed_deg_s);
    printf("Pauses %.0f s at target, then returns to 0 at %.2f deg/s.\r\n> ",
           PAUSE_US / 1000000.0, RETURN_ARM_SPEED_DEG_S);
    fflush(stdout);
}

bool parse_float_value(const char *str, float *out) {
    while (isspace((unsigned char)*str)) ++str;
    char *end;
    float val = strtof(str, &end);
    bool has_number = (end != str);
    while (isspace((unsigned char)*end)) ++end;
    if (has_number && *end == '\0' && isfinite(val)) {
        *out = val;
        return true;
    }
    return false;
}

void process_command_line(const char *line) {
    while (isspace((unsigned char)*line)) ++line;
    if (*line == '\0') return;

    // Set outbound motor acceleration: "a 50"
    if (*line == 'a' || *line == 'A') {
        float new_accel;
        if (!parse_float_value(line + 1, &new_accel)) {
            printf("Invalid accel. Example: a 50\r\n");
            return;
        }
        if (new_accel < MIN_ALLOWED_ACCEL) new_accel = MIN_ALLOWED_ACCEL;
        if (new_accel > MAX_ALLOWED_ACCEL) new_accel = MAX_ALLOWED_ACCEL;

        uint32_t irq_state = save_and_disable_interrupts();
        bool updated = (motion_state == MotionState::Idle);
        if (updated) outbound_accel = new_accel;
        restore_interrupts(irq_state);

        if (updated) {
            printf("Outbound accel set to %.1f rad/s^2 (arm: %.1f rad/s^2)\r\n",
                   new_accel, new_accel / GEAR_RATIO);
        } else {
            printf("Busy - wait for move to finish.\r\n");
        }
        return;
    }

    // Set optional outbound arm speed cap: "v 360"
    if (*line == 'v' || *line == 'V') {
        float new_speed;
        if (!parse_float_value(line + 1, &new_speed)) {
            printf("Invalid speed. Example: v 360\r\n");
            return;
        }
        if (new_speed < 5.0f) new_speed = 5.0f;
        if (new_speed > MAX_ARM_SPEED_DEG_S) new_speed = MAX_ARM_SPEED_DEG_S;

        uint32_t irq_state = save_and_disable_interrupts();
        bool updated = (motion_state == MotionState::Idle);
        if (updated) outbound_speed_deg_s = new_speed;
        restore_interrupts(irq_state);

        if (updated) {
            printf("Outbound speed cap set to %.1f deg/s\r\n", new_speed);
        } else {
            printf("Busy - wait for move to finish.\r\n");
        }
        return;
    }

    // Angle command: "<angle_deg>"
    float requested_deg;
    if (!parse_float_value(line, &requested_deg)) {
        printf("Enter an angle (e.g. 45), 'a <accel>', or 'v <deg/s>'.\r\n");
        return;
    }
    if (requested_deg > MAX_ARM_ANGLE_DEG) {
        requested_deg = MAX_ARM_ANGLE_DEG;
        printf("Clamped to +%.1f deg\r\n", MAX_ARM_ANGLE_DEG);
    } else if (requested_deg < -MAX_ARM_ANGLE_DEG) {
        requested_deg = -MAX_ARM_ANGLE_DEG;
        printf("Clamped to -%.1f deg\r\n", MAX_ARM_ANGLE_DEG);
    }

    float requested_rad = requested_deg * DEG_TO_RAD;
    uint32_t irq_state = save_and_disable_interrupts();
    bool accepted = (motion_state == MotionState::Idle);
    float accel_snap = outbound_accel;
    float speed_snap = outbound_speed_deg_s;
    if (accepted) {
        pending_arm_angle = requested_rad;
        motion_state = MotionState::CommandPending;
    }
    restore_interrupts(irq_state);

    if (!accepted) {
        printf("Busy - wait for move to finish.\r\n");
    } else if (add_alarm_in_us(1000, motion_alarm_callback, NULL, true) > 0) {
        printf("Moving to %.1f deg (accel=%.1f rad/s^2, vmax=%.0f deg/s)...\r\n",
               requested_deg, accel_snap, speed_snap);
    } else {
        motion_state = MotionState::Idle;
        printf("Could not schedule the move. Try again.\r\n");
    }
}

void check_for_usb_command() {
    int ch;
    while ((ch = getchar_timeout_us(0)) != PICO_ERROR_TIMEOUT) {
        char c = (char)ch;

        if (c == '\n' && last_was_cr) {
            last_was_cr = false;
            continue;
        }
        last_was_cr = (c == '\r');

        if (motion_state != MotionState::Idle) {
            rx_index = 0;
            discard_rx_line = true;
        }

        if (c == '\n' || c == '\r') {
            printf("\r\n");
            if (!discard_rx_line && rx_index > 0) {
                rx_buffer[rx_index] = '\0';
                process_command_line(rx_buffer);
            } else if (discard_rx_line) {
                printf("Busy - wait for move to finish.\r\n");
            }
            rx_index = 0;
            discard_rx_line = false;
            printf("> ");
            fflush(stdout);
        } else if (c == '\b' || c == 0x7F) {
            if (!discard_rx_line && rx_index > 0) {
                rx_index--;
                printf("\b \b");
                fflush(stdout);
            }
        } else if (!discard_rx_line && isprint((unsigned char)c)) {
            if (rx_index < (int)sizeof(rx_buffer) - 1) {
                rx_buffer[rx_index++] = c;
                putchar(c);
                fflush(stdout);
            } else {
                rx_index = 0;
                discard_rx_line = true;
            }
        }
    }
}

void setup_hardware() {
    gpio_init(STEP_PIN);
    gpio_set_dir(STEP_PIN, GPIO_OUT);
    gpio_put(STEP_PIN, 0);

    gpio_init(DIR_PIN);
    gpio_set_dir(DIR_PIN, GPIO_OUT);
    gpio_put(DIR_PIN, 0);
}

// ==========================================
// 7. MAIN EXECUTION
// ==========================================
int main() {
    stdio_init_all();
    setup_hardware();

#if LIB_PICO_STDIO_USB
    bool usb_was_connected = false;
#endif

    while (true) {
#if LIB_PICO_STDIO_USB
        bool usb_connected = stdio_usb_connected();
        if (usb_connected && !usb_was_connected) {
            sleep_ms(100);
            print_banner();
        }
        usb_was_connected = usb_connected;
#endif
        if (outbound_completed) {
            uint32_t irq_state = save_and_disable_interrupts();
            outbound_completed = false;
            uint64_t actual_us = last_outbound_actual_us;
            float planned_s = last_outbound_planned_s;
            float peak_deg_s = last_outbound_peak_deg_s;
            restore_interrupts(irq_state);

            printf("\r\nOutbound done: actual %.3f s vs planned %.3f s (peak %.1f deg/s). Returning in %.0f s...\r\n",
                   actual_us / 1000000.0, planned_s, peak_deg_s, PAUSE_US / 1000000.0);
            fflush(stdout);
        }
        if (return_completed) {
            return_completed = false;
            printf("Return complete.\r\n> ");
            fflush(stdout);
        }
        check_for_usb_command();
    }

    return 0;
}