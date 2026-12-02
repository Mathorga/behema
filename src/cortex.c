#include "cortex.h"

// The state word must be initialized to non-zero.
uint32_t bhm_xorshf32(
    uint32_t state
) {
    // Algorithm "xor" from p. 4 of Marsaglia, "Xorshift RNGs".
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

uint32_t bhm_mutate_value(
    uint32_t value,
    uint32_t min,
    uint32_t max,
    bhm_rand_state_t rand_state
) {
    // The step is proportional to the value, so that both small and large values change meaningfully:
    // +-1 would be invisible on a chance out of 0xFFFF, while a fixed large step would wipe out small values.
    uint32_t step = value / 8 > 0 ? value / 8 : 1;

    // Bit 16 decides the direction: the lower 16 bits are used by callers to decide whether to mutate at all.
    if ((rand_state >> 0x10U) & 0x01U) {
        // Decrease, without going below min (and without wrapping around below 0).
        value = value > min + step ? value - step : min;
    } else {
        // Increase, without going above max.
        value = value + step < max ? value + step : max;
    }

    return value;
}


// ##########################################
// Initialization functions.
// ##########################################

bhm_error_code_t bhm_o2d_init(
    bhm_output2d_t** output,
    bhm_cortex_size_t x0,
    bhm_cortex_size_t y0,
    bhm_cortex_size_t x1,
    bhm_cortex_size_t y1
) {
    // Make sure the provided size is correct.
    if (x1 <= x0 || y1 <= y0) {
        return BHM_ERROR_SIZE_WRONG;
    }
    // Allocate the output.
    (*output) = (bhm_output2d_t*) malloc(sizeof(bhm_output2d_t));
    if ((*output) == NULL) {
        return BHM_ERROR_FAILED_ALLOC;
    }

    (*output)->x0 = x0;
    (*output)->y0 = y0;
    (*output)->x1 = x1;
    (*output)->y1 = y1;

    // Allocate values.
    (*output)->values = (bhm_ticks_count_t*) malloc((x1 - x0) * (y1 - y0) * sizeof(bhm_ticks_count_t));
    if ((*output)->values == NULL) {
        printf("ERROR_ALLOCATING_VALUES\n");
        return BHM_ERROR_FAILED_ALLOC;
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_alloc(
    bhm_cortex2d_t** cortex
) {
    // Allocate the cortex.
    (*cortex) = (bhm_cortex2d_t*) malloc(sizeof(bhm_cortex2d_t));
    if ((*cortex) == NULL) return BHM_ERROR_FAILED_ALLOC;

    return BHM_ERROR_NONE;
}

/// @brief Computes the starting random state of a neuron from its cortex' random state and its index in the cortex.
/// Every neuron gets a different state, and cortices with different random states get different states for all their neurons.
static bhm_rand_state_t bhm_neuron_seed(
    bhm_rand_state_t cortex_rand_state,
    bhm_cortex_size_t neuron_index
) {
    // Spread neurons apart by a different offset each, then mix with a few xorshift rounds, so that nearby neurons
    // (and nearby cortex states) don't end up with similar sequences.
    bhm_rand_state_t state = cortex_rand_state + BHM_RAND_OFFSET * (neuron_index + 1);

    // 0 is a fixed point of xorshift (it would only ever produce 0s), while any other state never reaches 0.
    if (state == 0x00U) state = BHM_RAND_OFFSET;

    for (uint32_t i = 0; i < 3; i++) state = bhm_xorshf32(state);

    return state;
}

bhm_error_code_t bhm_crx2d_init(
    bhm_cortex2d_t* cortex,
    bhm_cortex_size_t width,
    bhm_cortex_size_t height,
    bhm_nh_radius_t nh_radius
) {
    if (BHM_NH_COUNT_2D(BHM_NH_DIAM_2D(nh_radius)) > sizeof(bhm_nh_mask_t) * 8) {
        // The provided radius makes for too many neighbors, which will end up in overflows, resulting in unexpected behavior during syngen.
        return BHM_ERROR_NH_RADIUS_TOO_BIG;
    }

    // Make sure the provided size is not below the minimum.
    if (width < BHM_MIN_CORTEX_WIDTH) return BHM_ERROR_SIZE_WRONG;
    if (height < BHM_MIN_CORTEX_HEIGHT) return BHM_ERROR_SIZE_WRONG;

    // Setup cortex properties.
    cortex->width = width;
    cortex->height = height;
    cortex->evol_step = BHM_DEFAULT_EVOL_STEP;
    cortex->pulse_window = BHM_DEFAULT_PULSE_WINDOW;

    cortex->nh_radius = nh_radius;
    cortex->fire_threshold = BHM_DEFAULT_THRESHOLD;
    cortex->recovery_value = BHM_DEFAULT_RECOVERY_VALUE;
    cortex->exc_value = BHM_DEFAULT_EXC_VALUE;
    cortex->decay_value = BHM_DEFAULT_DECAY_RATE;
    cortex->rand_state = BHM_RAND_OFFSET;
    cortex->syngen_chance = BHM_DEFAULT_SYNGEN_CHANCE;
    cortex->synstr_chance = BHM_DEFAULT_SYNSTR_CHANCE;
    cortex->modstr_chance = BHM_DEFAULT_MODSTR_CHANCE;
    cortex->elig_window = BHM_DEFAULT_ELIG_WINDOW;
    cortex->synscale_chance = BHM_DEFAULT_SYNSCALE_CHANCE;
    cortex->target_pulse = BHM_DEFAULT_TARGET_PULSE;
    cortex->max_tot_strength = BHM_DEFAULT_MAX_TOT_STRENGTH;
    cortex->max_syn_count = BHM_DEFAULT_MAX_TOUCH * BHM_NH_COUNT_2D(BHM_NH_DIAM_2D(nh_radius));
    cortex->inhexc_range = BHM_DEFAULT_INHEXC_RANGE;

    cortex->sample_window = BHM_DEFAULT_SAMPLE_WINDOW;
    cortex->pulse_mapping = BHM_PULSE_MAPPING_LINEAR;

    // Allocate neurons.
    cortex->neurons = (bhm_neuron_t*) malloc(cortex->width * cortex->height * sizeof(bhm_neuron_t));
    if (cortex->neurons == NULL) return BHM_ERROR_FAILED_ALLOC;

    // Setup neurons' properties.
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            bhm_neuron_t* neuron = &(cortex->neurons[BHM_IDX2D(x, y, cortex->width)]);

            neuron->synac_mask = 0x00U;
            neuron->synex_mask = 0x00U;
            neuron->synstr_mask_a = 0x00U;
            neuron->synstr_mask_b = 0x00U;
            neuron->synstr_mask_c = 0x00U;

            // The starting random state should be different for each neuron (otherwise repeating patterns occur) and should depend
            // on the cortex' random state (otherwise all cortices would share the same neurons' states).
            neuron->rand_state = bhm_neuron_seed(cortex->rand_state, BHM_IDX2D(x, y, cortex->width));
            neuron->pulse_mask = 0x00U;
            neuron->pulse = 0x00U;
            neuron->value = BHM_DEFAULT_STARTING_VALUE;
            neuron->max_syn_count = cortex->max_syn_count;
            neuron->syn_count = 0x00U;
            neuron->tot_syn_strength = 0x00U;
            neuron->inhexc_ratio = BHM_DEFAULT_INHEXC_RATIO;
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_rand_init(
    bhm_cortex2d_t* cortex,
    bhm_cortex_size_t width,
    bhm_cortex_size_t height,
    bhm_nh_radius_t nh_radius
) {
    // The provided radius makes for too many neighbors, which will end up in overflows, resulting in unexpected behavior during syngen.
    if (BHM_NH_COUNT_2D(BHM_NH_DIAM_2D(nh_radius)) > sizeof(bhm_nh_mask_t) * 8) return BHM_ERROR_NH_RADIUS_TOO_BIG;

    // Make sure the provided size is not below the minimum.
    if (width < BHM_MIN_CORTEX_WIDTH) return BHM_ERROR_SIZE_WRONG;
    if (height < BHM_MIN_CORTEX_HEIGHT) return BHM_ERROR_SIZE_WRONG;

    // Setup cortex properties.
    cortex->width = width;
    cortex->height = height;
    cortex->rand_state = (bhm_rand_state_t) time(NULL);
    cortex->evol_step = cortex->rand_state % BHM_EVOL_STEP_NEVER;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->pulse_window = cortex->rand_state % BHM_MAX_PULSE_WINDOW;

    cortex->nh_radius = nh_radius;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->fire_threshold = cortex->rand_state % BHM_MAX_THRESHOLD;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->recovery_value = (cortex->rand_state % BHM_MAX_RECOVERY_VALUE) - BHM_MAX_RECOVERY_VALUE;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->exc_value = cortex->rand_state % BHM_MAX_EXC_VALUE;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->decay_value = cortex->rand_state % BHM_MAX_DECAY_RATE;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->syngen_chance = cortex->rand_state % BHM_MAX_SYNGEN_CHANCE;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->synstr_chance = cortex->rand_state % BHM_MAX_SYNSTR_CHANCE;
    // Reward-modulated plasticity starts with default values instead of random ones, without drawing new random numbers,
    // so that all the other random values stay the same as before it was introduced.
    cortex->modstr_chance = BHM_DEFAULT_MODSTR_CHANCE;
    cortex->elig_window = BHM_DEFAULT_ELIG_WINDOW;
    cortex->synscale_chance = BHM_DEFAULT_SYNSCALE_CHANCE;
    cortex->target_pulse = BHM_DEFAULT_TARGET_PULSE;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->max_tot_strength = cortex->rand_state % BHM_MAX_MAX_TOT_STRENGTH;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->max_syn_count = cortex->rand_state % ((bhm_syn_count_t) (BHM_MAX_MAX_TOUCH * BHM_NH_COUNT_2D(BHM_NH_DIAM_2D(nh_radius))));
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->inhexc_range = cortex->rand_state % BHM_MAX_INHEXC_RANGE;

    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    cortex->sample_window = cortex->rand_state % BHM_MAX_SAMPLE_WINDOW;
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    // There are 4 possible pulse mappings, so pick one and assign it.
    int pulse_mapping = cortex->rand_state % 4 + 0x100000;
    cortex->pulse_mapping = pulse_mapping;

    // Allocate neurons.
    cortex->neurons = (bhm_neuron_t*) malloc(cortex->width * cortex->height * sizeof(bhm_neuron_t));
    if (cortex->neurons == NULL) return BHM_ERROR_FAILED_ALLOC;

    // Setup neurons' properties.
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            bhm_neuron_t* neuron = &cortex->neurons[BHM_IDX2D(x, y, cortex->width)];

            neuron->synac_mask = 0x00U;
            neuron->synex_mask = 0x00U;
            neuron->synstr_mask_a = 0x00U;
            neuron->synstr_mask_b = 0x00U;
            neuron->synstr_mask_c = 0x00U;

            // The starting random state should be different for each neuron (otherwise repeating patterns occur) and should depend
            // on the cortex' random state (otherwise all cortices would share the same neurons' states).
            neuron->rand_state = bhm_neuron_seed(cortex->rand_state, BHM_IDX2D(x, y, cortex->width));
            neuron->pulse_mask = 0x00U;
            neuron->pulse = 0x00U;
            neuron->value = BHM_DEFAULT_STARTING_VALUE;
            neuron->rand_state = bhm_xorshf32(neuron->rand_state);
            neuron->max_syn_count = neuron->rand_state % cortex->max_syn_count;
            neuron->syn_count = 0x00U;
            neuron->tot_syn_strength = 0x00U;
            neuron->rand_state = bhm_xorshf32(neuron->rand_state);
            neuron->inhexc_ratio = neuron->rand_state % cortex->inhexc_range;
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_create(
    bhm_cortex2d_t** cortex,
    bhm_cortex_size_t width,
    bhm_cortex_size_t height,
    bhm_nh_radius_t nh_radius
) {
    bhm_error_code_t error;

    // Allocate the cortex.
    error = bhm_crx2d_alloc(cortex);
    if (error != BHM_ERROR_NONE) {
        return error;
    }

    // Initialize its values.
    error = bhm_crx2d_init(*cortex, width, height, nh_radius);
    if (error != BHM_ERROR_NONE) {
        return error;
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_create(
    bhm_context2d_t** context,
    bhm_cortex_size_t width,
    bhm_cortex_size_t height,
    bhm_nh_radius_t nh_radius
) {
    // First allocate the context itself.
    (*context) = (bhm_context2d_t*) malloc(sizeof(bhm_context2d_t));
    if ((*context) == NULL) return BHM_ERROR_FAILED_ALLOC;

    // Then allocate its cortices.
    bhm_error_code_t error = BHM_ERROR_NONE;
    error = bhm_crx2d_create(&((*context)->even_cortex), width, height, nh_radius);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_create(&((*context)->odd_cortex), width, height, nh_radius);
    if (error != BHM_ERROR_NONE) return error;

    // Allocate the cortices counters.
    (*context)->counts = (bhm_cortex_counts_t*) malloc(sizeof(bhm_cortex_counts_t));
    (*context)->counts->ticks_count = 0x00;
    (*context)->counts->evols_count = 0x00;

    // Finally setup inputs and outputs counts.
    (*context)->inputs_count = 0;
    (*context)->inputs = NULL;
    (*context)->outputs_count = 0;
    (*context)->outputs = NULL;

    // No modulation until some is added.
    (*context)->modulation = 0x00;

    return error;
}

bhm_error_code_t bhm_o2d_destroy(
    bhm_output2d_t* output
) {
    // Free values.
    free(output->values);

    // Free output.
    free(output);

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_destroy(
    bhm_cortex2d_t* cortex
) {
    // Free neurons.
    free(cortex->neurons);

    // Free cortex.
    free(cortex);

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_destroy(
    bhm_context2d_t* context
) {
    bhm_error_code_t error = BHM_ERROR_NONE;

    error = bhm_crx2d_destroy(context->even_cortex);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_destroy(context->odd_cortex);
    if (error != BHM_ERROR_NONE) return error;

    // Free inputs: the context owns the inputs added to it, so both their values and the inputs themselves are freed.
    for (bhm_cortex_size_t i = 0; i < context->inputs_count; i++) {
        bhm_i2d_destroy(context->inputs[i]);
    }
    free(context->inputs);

    // Free outputs, same as inputs.
    for (bhm_cortex_size_t i = 0; i < context->outputs_count; i++) {
        bhm_o2d_destroy(context->outputs[i]);
    }
    free(context->outputs);

    // Free counters and the context itself.
    free(context->counts);
    free(context);

    return error;
}

bhm_error_code_t bhm_crx2d_copy(
    bhm_cortex2d_t* to,
    bhm_cortex2d_t* from
) {
    to->width = from->width;
    to->height = from->height;
    to->evol_step = from->evol_step;
    to->pulse_window = from->pulse_window;

    to->nh_radius = from->nh_radius;
    to->fire_threshold = from->fire_threshold;
    to->recovery_value = from->recovery_value;
    to->exc_value = from->exc_value;
    to->decay_value = from->decay_value;
    to->syngen_chance = from->syngen_chance;
    to->synstr_chance = from->synstr_chance;
    to->modstr_chance = from->modstr_chance;
    to->elig_window = from->elig_window;
    to->synscale_chance = from->synscale_chance;
    to->target_pulse = from->target_pulse;
    to->max_tot_strength = from->max_tot_strength;
    to->max_syn_count = from->max_syn_count;
    to->inhexc_range = from->inhexc_range;

    to->sample_window = from->sample_window;
    to->pulse_mapping = from->pulse_mapping;

    for (bhm_cortex_size_t y = 0; y < from->height; y++) {
        for (bhm_cortex_size_t x = 0; x < from->width; x++) {
            to->neurons[BHM_IDX2D(x, y, from->width)] = from->neurons[BHM_IDX2D(x, y, from->width)];
        }
    }

    return BHM_ERROR_NONE;
}

// ##########################################
// ##########################################


// ##########################################
// Setter functions
// ##########################################

bhm_error_code_t bhm_crx2d_set_nhradius(
    bhm_cortex2d_t* cortex,
    bhm_nh_radius_t radius
) {
    // Make sure the provided radius is valid.
    if (radius <= 0 || BHM_NH_COUNT_2D(BHM_NH_DIAM_2D(radius)) > sizeof(bhm_nh_mask_t) * 8) {
        return BHM_ERROR_NH_RADIUS_TOO_BIG;
    }

    cortex->nh_radius = radius;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_nhradius(
    bhm_context2d_t* context,
    bhm_nh_radius_t radius
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_nhradius(context->even_cortex, radius);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_nhradius(context->odd_cortex, radius);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bh_crx2d_set_nhmask(
    bhm_cortex2d_t* cortex,
    bhm_nh_mask_t mask
) {
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            cortex->neurons[BHM_IDX2D(x, y, cortex->width)].synac_mask = mask;
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_nhmask(
    bhm_context2d_t* context,
    bhm_nh_mask_t mask
) {
    bhm_error_code_t error;

    error = bh_crx2d_set_nhmask(context->even_cortex, mask);
    if (error != BHM_ERROR_NONE) return error;
    error = bh_crx2d_set_nhmask(context->odd_cortex, mask);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_evol_step(
    bhm_cortex2d_t* cortex,
    bhm_evol_step_t evol_step
) {
    cortex->evol_step = evol_step;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_evol_step(
    bhm_context2d_t* context,
    bhm_evol_step_t evol_step
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_evol_step(context->even_cortex, evol_step);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_evol_step(context->odd_cortex, evol_step);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_pulse_window(
    bhm_cortex2d_t* cortex,
    bhm_ticks_count_t window
) {
    // The given window size must be between 0 and the pulse mask size (in bits).
    if (window >= 0x00u && window < (sizeof(bhm_pulse_mask_t) * 8)) {
        cortex->pulse_window = window;
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_pulse_window(
    bhm_context2d_t* context,
    bhm_ticks_count_t window
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_pulse_window(context->even_cortex, window);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_pulse_window(context->odd_cortex, window);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_sample_window(
    bhm_cortex2d_t* cortex,
    bhm_ticks_count_t sample_window
) {
    cortex->sample_window = sample_window;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_sample_window(
    bhm_context2d_t* context,
    bhm_ticks_count_t sample_window
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_sample_window(context->even_cortex, sample_window);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_sample_window(context->odd_cortex, sample_window);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_fire_threshold(
    bhm_cortex2d_t* cortex,
    bhm_neuron_value_t threshold
) {
    cortex->fire_threshold = threshold;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_syngen_chance(
    bhm_cortex2d_t* cortex,
    bhm_chance_t syngen_chance
) {
    // TODO Check for max value.
    cortex->syngen_chance = syngen_chance;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_synstr_chance(
    bhm_cortex2d_t* cortex,
    bhm_chance_t synstr_chance
) {
    // TODO Check for max value.
    cortex->synstr_chance = synstr_chance;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_modstr_chance(
    bhm_cortex2d_t* cortex,
    bhm_chance_t modstr_chance
) {
    // Chances are compared with 16-bit random numbers, so higher values would make no difference.
    if (modstr_chance > BHM_MAX_MODSTR_CHANCE) return BHM_ERROR_SIZE_WRONG;

    cortex->modstr_chance = modstr_chance;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_modstr_chance(
    bhm_context2d_t* context,
    bhm_chance_t modstr_chance
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_modstr_chance(context->even_cortex, modstr_chance);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_modstr_chance(context->odd_cortex, modstr_chance);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_elig_window(
    bhm_cortex2d_t* cortex,
    bhm_ticks_count_t elig_window
) {
    // A 0 window would make no synapse eligible, and windows above BHM_MAX_ELIG_WINDOW don't fit in the pulse masks.
    if (elig_window < 0x01U || elig_window > BHM_MAX_ELIG_WINDOW) return BHM_ERROR_SIZE_WRONG;

    cortex->elig_window = elig_window;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_elig_window(
    bhm_context2d_t* context,
    bhm_ticks_count_t elig_window
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_elig_window(context->even_cortex, elig_window);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_elig_window(context->odd_cortex, elig_window);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_rand_state(
    bhm_cortex2d_t* cortex,
    bhm_rand_state_t rand_state
) {
    // 0 is a fixed point of xorshift (it would only ever produce 0s).
    cortex->rand_state = rand_state == 0x00U ? BHM_RAND_OFFSET : rand_state;

    for (bhm_cortex_size_t i = 0; i < cortex->width * cortex->height; i++) {
        cortex->neurons[i].rand_state = bhm_neuron_seed(cortex->rand_state, i);
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_synscale_chance(
    bhm_cortex2d_t* cortex,
    bhm_chance_t synscale_chance
) {
    // Chances are compared with 16-bit random numbers, so higher values would make no difference.
    if (synscale_chance > BHM_MAX_SYNSCALE_CHANCE) return BHM_ERROR_SIZE_WRONG;

    cortex->synscale_chance = synscale_chance;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_synscale_chance(
    bhm_context2d_t* context,
    bhm_chance_t synscale_chance
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_synscale_chance(context->even_cortex, synscale_chance);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_synscale_chance(context->odd_cortex, synscale_chance);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_target_pulse(
    bhm_cortex2d_t* cortex,
    bhm_ticks_count_t target_pulse
) {
    // Neurons can't record more pulses than the bits in their pulse mask.
    if (target_pulse > BHM_MAX_TARGET_PULSE) return BHM_ERROR_SIZE_WRONG;

    cortex->target_pulse = target_pulse;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_target_pulse(
    bhm_context2d_t* context,
    bhm_ticks_count_t target_pulse
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_target_pulse(context->even_cortex, target_pulse);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_target_pulse(context->odd_cortex, target_pulse);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_max_syn_count(
    bhm_cortex2d_t* cortex,
    bhm_syn_count_t syn_count
) {
    cortex->max_syn_count = syn_count;

    // The tick reads each neuron's own max, not the cortex', so neurons need to be updated too.
    for (bhm_cortex_size_t i = 0; i < cortex->width * cortex->height; i++) {
        cortex->neurons[i].max_syn_count = syn_count;
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_max_syn_count(
    bhm_context2d_t* context,
    bhm_syn_count_t syn_count
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_max_syn_count(context->even_cortex, syn_count);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_max_syn_count(context->odd_cortex, syn_count);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_max_touch(
    bhm_cortex2d_t* cortex,
    float touch
) {
    // Only set touch if a valid value is provided.
    if (touch <= 1 && touch >= 0) {
        cortex->max_syn_count = touch * BHM_NH_COUNT_2D(BHM_NH_DIAM_2D(cortex->nh_radius));
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_pulse_mapping(
    bhm_cortex2d_t* cortex,
    bhm_pulse_mapping_t pulse_mapping
) {
    cortex->pulse_mapping = pulse_mapping;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_set_pulse_mapping(
    bhm_context2d_t* context,
    bhm_pulse_mapping_t pulse_mapping
) {
    bhm_error_code_t error;

    error = bhm_crx2d_set_pulse_mapping(context->even_cortex, pulse_mapping);
    if (error != BHM_ERROR_NONE) return error;
    error = bhm_crx2d_set_pulse_mapping(context->odd_cortex, pulse_mapping);
    if (error != BHM_ERROR_NONE) return error;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_inhexc_range(
    bhm_cortex2d_t* cortex,
    bhm_chance_t inhexc_range
) {
    cortex->inhexc_range = inhexc_range;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_set_inhexc_ratio(
    bhm_cortex2d_t* cortex,
    bhm_chance_t inhexc_ratio
) {
    if (inhexc_ratio <= cortex->inhexc_range) {
        for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
            for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
                cortex->neurons[BHM_IDX2D(x, y, cortex->width)].inhexc_ratio = inhexc_ratio;
            }
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_syn_disable(
    bhm_cortex2d_t* cortex,
    bhm_cortex_size_t x0,
    bhm_cortex_size_t y0,
    bhm_cortex_size_t x1,
    bhm_cortex_size_t y1
) {
    // Make sure the provided values are within the cortex size.
    if (x0 >= 0 && y0 >= 0 && x1 <= cortex->width && y1 <= cortex->height) {
        for (bhm_cortex_size_t y = y0; y < y1; y++) {
            for (bhm_cortex_size_t x = x0; x < x1; x++) {
                cortex->neurons[BHM_IDX2D(x, y, cortex->width)].max_syn_count = 0x00U;
            }
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_mutate_shape(
    bhm_cortex2d_t *cortex,
    bhm_chance_t mut_chance
) {
    // Mutate the cortex height.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        // Decide the index at which to insert/delete the row.
        bhm_cortex_size_t row_index = cortex->rand_state % cortex->height;

        // Decide whether to increase or decrease the cortex height.
        if ((cortex->rand_state & 0x01) == 0x00) {
            bhm_crx2d_add_row(cortex, row_index);
        } else if (cortex->height > BHM_MIN_CORTEX_HEIGHT) {
            bhm_crx2d_remove_row(cortex, row_index);
        }
    }

    // Mutate the cortex width.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        // Decide the index at which to insert/delete the column.
        bhm_cortex_size_t column_index = cortex->rand_state % cortex->width;

        // Decide whether to increase or decrease the cortex width.
        if ((cortex->rand_state & 0x01) == 0x00) {
            bhm_crx2d_add_column(cortex, column_index);
        } else if (cortex->width > BHM_MIN_CORTEX_WIDTH) {
            bhm_crx2d_remove_column(cortex, column_index);
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_mutate(
    bhm_cortex2d_t *cortex,
    bhm_chance_t mut_chance,
    bhm_bool_t mutate_shape
) {
    // Start by mutating the cortex itself, then go on to single neurons.

    if (mutate_shape) {
        // Mutate the cortex shape.
        bhm_error_code_t error = bhm_crx2d_mutate_shape(cortex, mut_chance);
        if (error != BHM_ERROR_NONE) {
            return error;
        }
    }

    // Each property is mutated independently: for each of them a new random number is drawn, and the property is mutated
    // if the number's lower 16 bits are below mut_chance (chances are out of 0xFFFF). bhm_mutate_value then uses the upper 16 bits.

    // Mutate pulse window. It's used to read the pulse masks, so it must stay below their size in bits.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->pulse_window = bhm_mutate_value(cortex->pulse_window, 0x01U, (sizeof(bhm_pulse_mask_t) * 8) - 1, cortex->rand_state);
    }

    // Mutate fire threshold.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->fire_threshold = bhm_mutate_value(cortex->fire_threshold, 0x01U, BHM_MAX_THRESHOLD, cortex->rand_state);
    }

    // Mutate syngen chance.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->syngen_chance = bhm_mutate_value(cortex->syngen_chance, 0x00U, BHM_MAX_SYNGEN_CHANCE, cortex->rand_state);
    }

    // Mutate synstr chance.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->synstr_chance = bhm_mutate_value(cortex->synstr_chance, 0x00U, BHM_MAX_SYNSTR_CHANCE, cortex->rand_state);
    }

    // Mutate modstr chance.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->modstr_chance = bhm_mutate_value(cortex->modstr_chance, 0x00U, BHM_MAX_MODSTR_CHANCE, cortex->rand_state);
    }

    // Mutate eligibility window.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->elig_window = bhm_mutate_value(cortex->elig_window, 0x01U, BHM_MAX_ELIG_WINDOW, cortex->rand_state);
    }

    // Mutate synscale chance.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->synscale_chance = bhm_mutate_value(cortex->synscale_chance, 0x00U, BHM_MAX_SYNSCALE_CHANCE, cortex->rand_state);
    }

    // Mutate target pulse.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->target_pulse = bhm_mutate_value(cortex->target_pulse, 0x00U, BHM_MAX_TARGET_PULSE, cortex->rand_state);
    }

    // Mutate max tot strength.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->max_tot_strength = bhm_mutate_value(cortex->max_tot_strength, 0x01U, BHM_MAX_MAX_TOT_STRENGTH, cortex->rand_state);
    }

    // Mutate max synapses count. A max above the number of neighbors makes no difference, so it's capped there.
    cortex->rand_state = bhm_xorshf32(cortex->rand_state);
    if ((cortex->rand_state & 0xFFFFU) < mut_chance) {
        cortex->max_syn_count = bhm_mutate_value(cortex->max_syn_count, 0x00U, BHM_NH_COUNT_2D(BHM_NH_DIAM_2D(cortex->nh_radius)), cortex->rand_state);
    }

    // Mutate neurons.
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            bhm_n2d_mutate(&(cortex->neurons[BHM_IDX2D(x, y, cortex->width)]), mut_chance);
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_n2d_mutate(
    bhm_neuron_t* neuron,
    bhm_chance_t mut_chance
) {
    // Same scheme as bhm_crx2d_mutate: lower 16 bits decide whether to mutate, upper 16 bits decide how.

    // Mutate max syn count. A neuron can't have more synapses than bits in its masks.
    neuron->rand_state = bhm_xorshf32(neuron->rand_state);
    if ((neuron->rand_state & 0xFFFFU) < mut_chance) {
        neuron->max_syn_count = bhm_mutate_value(neuron->max_syn_count, 0x00U, sizeof(bhm_nh_mask_t) * 8, neuron->rand_state);
    }

    // Mutate inhexc ratio.
    neuron->rand_state = bhm_xorshf32(neuron->rand_state);
    if ((neuron->rand_state & 0xFFFFU) < mut_chance) {
        neuron->inhexc_ratio = bhm_mutate_value(neuron->inhexc_ratio, 0x00U, BHM_MAX_INHEXC_RANGE, neuron->rand_state);
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_add_input(
    bhm_context2d_t* context,
    bhm_input2d_t* input
) {
    context->inputs_count++;

    // Reallocate inputs.
    context->inputs = (bhm_input2d_t**) realloc(context->inputs, context->inputs_count * sizeof(bhm_input2d_t*));
    if (context->inputs == NULL) {
        return BHM_ERROR_FAILED_ALLOC;
    }

    context->inputs[context->inputs_count - 1] = input;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_add_output(
    bhm_context2d_t* context,
    bhm_output2d_t* output
) {
    context->outputs_count++;

    // Reallocate inputs.
    context->outputs = (bhm_output2d_t**) realloc(context->outputs, context->outputs_count * sizeof(bhm_output2d_t*));
    if (context->outputs == NULL) {
        return BHM_ERROR_FAILED_ALLOC;
    }

    context->outputs[context->outputs_count - 1] = output;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_ctx2d_add_modulation(
    bhm_context2d_t* context,
    bhm_modulation_t modulation
) {
    // Sum on 32 bits, so that the sum can't overflow before being clamped.
    int32_t sum = (int32_t) context->modulation + (int32_t) modulation;

    if (sum > BHM_MAX_MODULATION) sum = BHM_MAX_MODULATION;
    if (sum < -BHM_MAX_MODULATION) sum = -BHM_MAX_MODULATION;

    context->modulation = (bhm_modulation_t) sum;

    return BHM_ERROR_NONE;
}
// ##########################################
// ##########################################


// ##########################################
// Getter functions
// ##########################################

bhm_error_code_t bhm_crx2d_to_string(
    bhm_cortex2d_t* cortex,
    char* result
) {
    int string_length = 0;

    // Header.
    string_length += sprintf(result + string_length, "\ncortex(\n");

    // Data.
    string_length += sprintf(result + string_length, "\twidth:%d\n", cortex->width);
    string_length += sprintf(result + string_length, "\theight:%d\n", cortex->height);
    string_length += sprintf(result + string_length, "\tnh_radius:%d\n", cortex->nh_radius);
    string_length += sprintf(result + string_length, "\tpulse_window:%d\n", cortex->pulse_window);
    string_length += sprintf(result + string_length, "\tsample_window:%d\n", cortex->sample_window);

    // Footer.
    string_length += sprintf(result + string_length, ")\n");

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_get_spiking_state(
    bhm_cortex2d_t* cortex,
    bhm_bool_t* result
) {
    // Loop through the provided cortex' neurons.
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            // Store true if the value of the neuron at location (x, y) is above the cortex' threshold value.
            result[BHM_IDX2D(x, y, cortex->width)] = cortex->neurons[BHM_IDX2D(x, y, cortex->width)].value > cortex->fire_threshold;
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_get_synout_state(
    bhm_cortex2d_t* cortex,
    bhm_syn_count_t* result
) {
    // Loop through the provided cortex' neurons.
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            // Store the synapses count value for the neuron at location (x, y).
            result[BHM_IDX2D(x, y, cortex->width)] = cortex->neurons[BHM_IDX2D(x, y, cortex->width)].syn_count;
        }
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_o2d_mean(
    bhm_output2d_t* output,
    bhm_ticks_count_t* result
) {
    // Compute the output size beforehand.
    bhm_cortex_size_t output_width = output->x1 - output->x0;
    bhm_cortex_size_t output_height = output->y1 - output->y0;
    bhm_cortex_size_t output_size = output_width * output_height;

    // Compute the sum of the values.
    bhm_ticks_count_t total = 0;
    for (bhm_cortex_size_t i = 0; i < output_size; i++) {
        total += output->values[i];
    }

    // Store the mean value in the provided pointer.
    (*result) = (bhm_ticks_count_t) (total / output_size);

    return BHM_ERROR_NONE;
}

// ##########################################
// ##########################################


// ##########################################
// Utility Functions.
// ##########################################

bhm_error_code_t bhm_crx2d_add_row(
    bhm_cortex2d_t* cortex,
    bhm_cortex_size_t index
) {
    if (index > cortex->height - 1) return BHM_ERROR_SIZE_WRONG;

    bhm_cortex_size_t new_height = cortex->height + 1;

    // Allocate a temporary array of neurons.
    bhm_neuron_t* tmp_neurons = (bhm_neuron_t*) malloc(cortex->width * new_height * sizeof(bhm_neuron_t));
    if (tmp_neurons == NULL) return BHM_ERROR_FAILED_ALLOC;

    // Move all neurons to their new location.
    // TODO Could this be performed using memmove?
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            if (y < index) {
                tmp_neurons[BHM_IDX2D(x, y, cortex->width)] = cortex->neurons[BHM_IDX2D(x, y, cortex->width)];
            } else if (y > index) {
                tmp_neurons[BHM_IDX2D(x, y + 1, cortex->width)] = cortex->neurons[BHM_IDX2D(x, y, cortex->width)];
            }
        }
    }

    // Initialize all new neurons with values from their neighbors.
    for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
        bhm_cortex_size_t y = index;
        bhm_neuron_t* neuron = &(cortex->neurons[BHM_IDX2D(x, y, cortex->width)]);

        neuron->synac_mask = 0x00U;
        neuron->synex_mask = 0x00U;
        neuron->synstr_mask_a = 0x00U;
        neuron->synstr_mask_b = 0x00U;
        neuron->synstr_mask_c = 0x00U;

        neuron->rand_state = BHM_RAND_OFFSET + x * y;
        neuron->pulse_mask = 0x00U;
        neuron->pulse = 0x00U;
        neuron->syn_count = 0x00U;
        neuron->tot_syn_strength = 0x00U;
        neuron->value = BHM_DEFAULT_STARTING_VALUE;

        // Max synapses count and inhibitory to excitatory ratio are the only neuron parameters that go through mutation,
        // so they need to be copied from neighboring neurons when mutating.
        // Using default values would not preserve evolutionary changes.
        int16_t max_syn_count = 0x00;
        int64_t inhexc_ratio = 0x00;

        bhm_cortex_size_t nh_diameter = BHM_NH_DIAM_2D(cortex->nh_radius);

        // Fetch neighbors' values.
        for (bhm_nh_radius_t j = 0; j < nh_diameter; j++) {
            for (bhm_nh_radius_t i = 0; i < nh_diameter; i++) {
                // Only include neurons from above and below the new row.
                if (i == x) continue;

                bhm_cortex_size_t neighbor_index = BHM_IDX2D(
                    BHM_WRAP(i, cortex->width),
                    BHM_WRAP(j, cortex->height),
                    cortex->width
                );

                bhm_neuron_t neighbor = cortex->neurons[neighbor_index];

                max_syn_count += neighbor.max_syn_count;
                inhexc_ratio += neighbor.inhexc_ratio;
            }
        }

        int32_t neighbors_count = (nh_diameter * (nh_diameter - 1));

        neuron->max_syn_count = max_syn_count / neighbors_count;
        neuron->inhexc_ratio = inhexc_ratio / neighbors_count;
    }

    cortex->height = new_height;
    free(cortex->neurons);
    cortex->neurons = tmp_neurons;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_add_column(
    bhm_cortex2d_t* cortex,
    bhm_cortex_size_t index
) {
    bhm_error_code_t error;

    error = bhm_crx2d_transpose(cortex);
    if (error != BHM_ERROR_NONE) {
        return error;
    }

    error = bhm_crx2d_add_row(cortex, index);
    if (error != BHM_ERROR_NONE) {
        return error;
    }

    error = bhm_crx2d_transpose(cortex);
    if (error != BHM_ERROR_NONE) {
        return error;
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_remove_row(
    bhm_cortex2d_t* cortex,
    bhm_cortex_size_t index
) {
    if (cortex->height <= 1) return BHM_ERROR_SIZE_WRONG;
    if (index > cortex->height - 1) return BHM_ERROR_SIZE_WRONG;

    bhm_cortex_size_t new_height = cortex->height - 1;

    // Allocate a temporary array of neurons.
    bhm_neuron_t* tmp_neurons = (bhm_neuron_t*) malloc(cortex->width * new_height * sizeof(bhm_neuron_t));
    if (tmp_neurons == NULL) return BHM_ERROR_FAILED_ALLOC;

    // Move all neurons to their new location.
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            if (y < index) {
                tmp_neurons[BHM_IDX2D(x, y, cortex->width)] = cortex->neurons[BHM_IDX2D(x, y, cortex->width)];
            } else if (y > index) {
                tmp_neurons[BHM_IDX2D(x, y - 1, cortex->width)] = cortex->neurons[BHM_IDX2D(x, y, cortex->width)];
            }
        }
    }

    cortex->height = new_height;
    free(cortex->neurons);
    cortex->neurons = tmp_neurons;

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_remove_column(
    bhm_cortex2d_t* cortex,
    bhm_cortex_size_t index
) {
    bhm_error_code_t error;

    error = bhm_crx2d_transpose(cortex);
    if (error != BHM_ERROR_NONE) {
        return error;
    }

    error = bhm_crx2d_remove_row(cortex, index);
    if (error != BHM_ERROR_NONE) {
        return error;
    }

    error = bhm_crx2d_transpose(cortex);
    if (error != BHM_ERROR_NONE) {
        return error;
    }

    return BHM_ERROR_NONE;
}

bhm_error_code_t bhm_crx2d_transpose(
    bhm_cortex2d_t* cortex
) {
    // Allocate a temporary neurons array.
    bhm_neuron_t* tmp_neurons = (bhm_neuron_t*) malloc(cortex->width * cortex->height * sizeof(bhm_neuron_t));
    if (tmp_neurons == NULL) return BHM_ERROR_FAILED_ALLOC;

    // Transpose the neurons matrix by swapping xs for ys.
    for (bhm_cortex_size_t y = 0; y < cortex->height; y++) {
        for (bhm_cortex_size_t x = 0; x < cortex->width; x++) {
            tmp_neurons[BHM_IDX2D(y, x, cortex->height)] = cortex->neurons[BHM_IDX2D(x, y, cortex->width)];
        }
    }

    // Store the newly populated neurons in the cortex.
    free(cortex->neurons);
    cortex->neurons = tmp_neurons;

    // Swap width with height.
    bhm_cortex_size_t cortex_width = cortex->width;
    cortex->width = cortex->height;
    cortex->height = cortex_width;

    return BHM_ERROR_NONE;
}

// ##########################################
// ##########################################