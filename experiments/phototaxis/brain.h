/*
*****************************************************************
brain.h

The phototaxis robot's brain: a context whose cortex has two input patches (one for each light sensor) and two output
patches (one for each wheel). Shared by the phototaxis experiment and its probe, so that both use exactly the same wiring.

Cortex layout (not to scale):
    +------------------------+
    | [sensor L]   [wheel L] |
    |                        |
    | [sensor R]   [wheel R] |
    +------------------------+
Each sensor is close to the wheel on its own side, so plain excitation spreading from a sensor to its nearest wheel makes
the robot turn away from the light. Turning towards it needs the opposite (crossed excitation, or uncrossed inhibition).

Copyright (C) 2026 Luka Micheletti
*****************************************************************
*/

#ifndef __PT_BRAIN__
#define __PT_BRAIN__

#include <math.h>

#include "behema.h"

// Input and output patches, see the layout in the header.
// The width can be overridden at compile time (-DPT_CORTEX_WIDTH=...) to try different distances between sensors and wheels.
#ifndef PT_CORTEX_WIDTH
#define PT_CORTEX_WIDTH 20
#endif
#define PT_CORTEX_HEIGHT 12
#define PT_NH_RADIUS 2
#define PT_PATCH_SIZE 4
#define PT_PATCH_MARGIN 1

typedef struct {
    bhm_context2d_t* context;
    bhm_input2d_t* left_sensor;
    bhm_input2d_t* right_sensor;
    bhm_output2d_t* left_wheel;
    bhm_output2d_t* right_wheel;
} pt_brain_t;

/// @brief Creates a brain (a context with its inputs and outputs) from the given genome cortex.
/// The genome is copied, so every brain starts from the same "newborn" state.
static bhm_error_code_t pt_brain_create(
    pt_brain_t* brain,
    bhm_cortex2d_t* genome
) {
    bhm_error_code_t error;

    error = bhm_ctx2d_create(&(brain->context), genome->width, genome->height, genome->nh_radius);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_copy(brain->context->even_cortex, genome);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_copy(brain->context->odd_cortex, genome);
    if (error != BHM_ERROR_NONE) return error;

    bhm_cortex_size_t left_x0 = PT_PATCH_MARGIN;
    bhm_cortex_size_t right_x0 = genome->width - PT_PATCH_MARGIN - PT_PATCH_SIZE;
    bhm_cortex_size_t top_y0 = PT_PATCH_MARGIN;
    bhm_cortex_size_t bottom_y0 = genome->height - PT_PATCH_MARGIN - PT_PATCH_SIZE;

    // Sensors on the left side of the cortex: left sensor on top, right sensor at the bottom.
    error = bhm_i2d_create(&(brain->left_sensor), left_x0, top_y0, left_x0 + PT_PATCH_SIZE, top_y0 + PT_PATCH_SIZE, BHM_DEFAULT_EXC_VALUE * 2, BHM_PULSE_MAPPING_FPROP);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_i2d_create(&(brain->right_sensor), left_x0, bottom_y0, left_x0 + PT_PATCH_SIZE, bottom_y0 + PT_PATCH_SIZE, BHM_DEFAULT_EXC_VALUE * 2, BHM_PULSE_MAPPING_FPROP);
    if (error != BHM_ERROR_NONE) return error;

    // Wheels on the right side of the cortex: left wheel on top, right wheel at the bottom.
    error = bhm_o2d_init(&(brain->left_wheel), right_x0, top_y0, right_x0 + PT_PATCH_SIZE, top_y0 + PT_PATCH_SIZE);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_o2d_init(&(brain->right_wheel), right_x0, bottom_y0, right_x0 + PT_PATCH_SIZE, bottom_y0 + PT_PATCH_SIZE);
    if (error != BHM_ERROR_NONE) return error;

    // The context owns its inputs and outputs from here on.
    error = bhm_ctx2d_add_input(brain->context, brain->left_sensor);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_ctx2d_add_input(brain->context, brain->right_sensor);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_ctx2d_add_output(brain->context, brain->left_wheel);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_ctx2d_add_output(brain->context, brain->right_wheel);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

/// @brief Sets all of an input's values from an intensity between 0 and 1.
static void pt_set_input(
    bhm_input2d_t* input,
    bhm_ticks_count_t sample_window,
    double intensity
) {
    // Values go from 0 to sample_window - 1. Values equal to the sample window never fire (see value_to_pulse),
    // which is used for darkness: 0 would still fire once per window.
    bhm_ticks_count_t value = (bhm_ticks_count_t) round(intensity * (sample_window - 1));
    if (value == 0) value = sample_window;

    for (bhm_cortex_size_t i = 0; i < (input->x1 - input->x0) * (input->y1 - input->y0); i++) {
        input->values[i] = value;
    }
}

/// @brief Reads an output's mean firing rate, between 0 (never fires) and 1 (fires at every tick of the pulse window).
static double pt_read_output(
    bhm_output2d_t* output,
    bhm_ticks_count_t pulse_window
) {
    double sum = 0.0;
    bhm_cortex_size_t count = (output->x1 - output->x0) * (output->y1 - output->y0);

    for (bhm_cortex_size_t i = 0; i < count; i++) {
        sum += output->values[i];
    }

    double rate = sum / count / (pulse_window + 1);
    return rate > 1.0 ? 1.0 : rate;
}

/// @brief Runs one control step: feeds the given sensor intensities (between 0 and 1) for one full sample window, so that
/// inputs are fully encoded, then reads the wheels' speeds (between 0 and 1).
static bhm_error_code_t pt_brain_step(
    pt_brain_t* brain,
    double left_intensity,
    double right_intensity,
    double* left_speed,
    double* right_speed
) {
    bhm_cortex2d_t* cortex = brain->context->even_cortex;

    pt_set_input(brain->left_sensor, cortex->sample_window, left_intensity);
    pt_set_input(brain->right_sensor, cortex->sample_window, right_intensity);

    for (bhm_ticks_count_t t = 0; t < cortex->sample_window; t++) {
        bhm_error_code_t error = ctx2d_tick(brain->context);
        if (error != BHM_ERROR_NONE) return error;
    }

    *left_speed = pt_read_output(brain->left_wheel, cortex->pulse_window);
    *right_speed = pt_read_output(brain->right_wheel, cortex->pulse_window);

    return BHM_ERROR_NONE;
}

#endif
