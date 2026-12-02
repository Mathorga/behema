/*
*****************************************************************
probe.c

Phototaxis probe: measures whether a newborn brain's wheels respond to which side the light is on, without any evolution.
This is the minimum a brain needs for the genetic algorithm to have something to work with.

Each brain is the default cortex used to start evolution in the phototaxis experiment, wired as in brain.h. Its sensors are
fed a fixed sequence of blocks: light on the left only, light on the right only, darkness, and again. For each brain this
measures:
    - activity: the cortex' mean firing rate, while lit and in the dark. Activity that stays high in the dark is
      self-sustained (it no longer depends on the inputs).
    - wheels: the wheels' mean speed while lit. Speeds stuck near 1 mean the output patches are flooded.
    - steering: how much the right wheel is faster than the left one with light on the left, minus the same with light on
      the right. Positive values turn the robot towards the light, negative values away from it, 0 means the wheels
      don't care where the light is. Evolution can flip the sign (by changing which synapses are inhibitory), but it
      can't create a response out of nothing, so |steering| is the main number to look at.
    - side signal: for each group of columns, the activity of the top half of the cortex minus the bottom half, with light
      on the left minus with light on the right. The left sensor is on top, so a positive value means that part of the
      cortex still knows which side the light is on. Going from the sensors (left) to the wheels (right), it shows where
      that information gets lost.

The experiment is repeated with different random seeds (each one gives a different brain) and with different ratios of
inhibitory synapses. Results are means over seeds, with their standard error.

Homeostatic plasticity can be enabled and the cortex' geometry changed from the command line:
    probe [synscale_chance [target_pulse [width [nh_radius]]]]
By default homeostatic plasticity is disabled and the geometry is the phototaxis experiment's one. The input and output
patches always stay at the cortex' left and right edges, so the width sets the distance between sensors and wheels.

Copyright (C) 2026 Luka Micheletti
*****************************************************************
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "behema.h"
#include "brain.h"

// Same length as a phototaxis episode.
#define PR_STEPS_COUNT 150
// Control steps per block of constant light. Firing rates are computed over the last pulse window (64 ticks, 4 control
// steps with the default sample window), so the first steps of each block still remember the previous one: only the
// last PR_MEASURED_STEPS steps of each block are measured.
#define PR_BLOCK_STEPS 10
#define PR_MEASURED_STEPS 5
// Steps at the beginning of life excluded from measurements, while the newborn brain grows its first synapses.
#define PR_DEVELOPMENT_STEPS 50
// Light intensity read by the lit sensor.
#define PR_LIGHT_INTENSITY 0.6
#define PR_SEEDS_COUNT 16
// Width of each group of columns in the side signal profile.
#define PR_PROFILE_GROUP 4
// Max number of groups, which limits the cortex' width to PR_MAX_PROFILE_GROUPS * PR_PROFILE_GROUP.
#define PR_MAX_PROFILE_GROUPS 8

// Block types, in the order they are presented.
#define PR_BLOCK_LEFT 0
#define PR_BLOCK_RIGHT 1
#define PR_BLOCK_DARK 2
#define PR_BLOCK_TYPES_COUNT 3

// Inhibitory synapses ratios to probe, out of the default inhexc_range (100), so they are percentages.
static const bhm_chance_t pr_inhexc_ratios[] = {0, 6, 12, 20, 28, 35, 50};
#define PR_RATIOS_COUNT (sizeof(pr_inhexc_ratios) / sizeof(bhm_chance_t))

typedef struct {
    double activity_lit;
    double activity_dark;
    double wheels_lit;
    double steering;
    double syn_count;
    double side_signal[PR_MAX_PROFILE_GROUPS];
} pr_result_t;

/// @brief Returns the last written cortex of the given context.
static bhm_cortex2d_t* pr_last_cortex(
    bhm_context2d_t* context
) {
    // ticks_count was incremented after the tick, so it points to the cortex to be read at the next tick.
    return context->counts->ticks_count % 2 ? context->odd_cortex : context->even_cortex;
}

/// @brief Computes the mean firing rate of the neurons in the given rectangle of the cortex, between 0 and 1.
static double pr_area_activity(
    bhm_cortex2d_t* cortex,
    bhm_cortex_size_t x0,
    bhm_cortex_size_t y0,
    bhm_cortex_size_t x1,
    bhm_cortex_size_t y1
) {
    double sum = 0.0;

    for (bhm_cortex_size_t y = y0; y < y1; y++) {
        for (bhm_cortex_size_t x = x0; x < x1; x++) {
            sum += cortex->neurons[BHM_IDX2D(x, y, cortex->width)].pulse;
        }
    }

    return sum / ((x1 - x0) * (y1 - y0)) / (cortex->pulse_window + 1);
}

/// @brief Runs the probe on a single brain.
static bhm_error_code_t pr_probe_brain(
    bhm_chance_t inhexc_ratio,
    bhm_chance_t synscale_chance,
    bhm_ticks_count_t target_pulse,
    bhm_cortex_size_t width,
    bhm_nh_radius_t nh_radius,
    uint32_t seed,
    pr_result_t* result
) {
    bhm_error_code_t error;

    // The same genome the phototaxis experiment starts evolution from.
    bhm_cortex2d_t genome;
    error = bhm_crx2d_init(&genome, width, PT_CORTEX_HEIGHT, nh_radius);
    if (error != BHM_ERROR_NONE) return error;
    bhm_crx2d_set_pulse_mapping(&genome, BHM_PULSE_MAPPING_FPROP);
    bhm_crx2d_set_inhexc_ratio(&genome, inhexc_ratio);
    bhm_crx2d_set_synscale_chance(&genome, synscale_chance);
    bhm_crx2d_set_target_pulse(&genome, target_pulse);
    // Each seed grows a different brain.
    bhm_crx2d_set_rand_state(&genome, seed);

    pt_brain_t brain;
    error = pt_brain_create(&brain, &genome);
    free(genome.neurons);
    if (error != BHM_ERROR_NONE) return error;

    // Sums and sample counts for each block type.
    double activity[PR_BLOCK_TYPES_COUNT] = {0.0};
    double wheels[PR_BLOCK_TYPES_COUNT] = {0.0};
    double turn[PR_BLOCK_TYPES_COUNT] = {0.0};
    double top_minus_bottom[PR_BLOCK_TYPES_COUNT][PR_MAX_PROFILE_GROUPS] = {{0.0}};
    // The last group may be narrower than the others, if the width is not a multiple of the group's.
    uint32_t groups_count = (width + PR_PROFILE_GROUP - 1) / PR_PROFILE_GROUP;
    uint32_t samples[PR_BLOCK_TYPES_COUNT] = {0};

    for (uint32_t step = 0; step < PR_STEPS_COUNT; step++) {
        uint32_t block_type = (step / PR_BLOCK_STEPS) % PR_BLOCK_TYPES_COUNT;
        double left_intensity = block_type == PR_BLOCK_LEFT ? PR_LIGHT_INTENSITY : 0.0;
        double right_intensity = block_type == PR_BLOCK_RIGHT ? PR_LIGHT_INTENSITY : 0.0;

        double left_speed;
        double right_speed;
        error = pt_brain_step(&brain, left_intensity, right_intensity, &left_speed, &right_speed);
        if (error != BHM_ERROR_NONE) return error;

        if (step >= PR_DEVELOPMENT_STEPS && step % PR_BLOCK_STEPS >= PR_BLOCK_STEPS - PR_MEASURED_STEPS) {
            bhm_cortex2d_t* cortex = pr_last_cortex(brain.context);
            activity[block_type] += pr_area_activity(cortex, 0, 0, cortex->width, cortex->height);
            for (uint32_t g = 0; g < groups_count; g++) {
                bhm_cortex_size_t x0 = g * PR_PROFILE_GROUP;
                bhm_cortex_size_t x1 = x0 + PR_PROFILE_GROUP < width ? x0 + PR_PROFILE_GROUP : width;
                top_minus_bottom[block_type][g] +=
                    pr_area_activity(cortex, x0, 0, x1, cortex->height / 2) -
                    pr_area_activity(cortex, x0, cortex->height / 2, x1, cortex->height);
            }
            wheels[block_type] += (left_speed + right_speed) / 2.0;
            // Positive when turning left (counterclockwise), see pt_move_robot.
            turn[block_type] += right_speed - left_speed;
            samples[block_type]++;
        }
    }

    for (uint32_t b = 0; b < PR_BLOCK_TYPES_COUNT; b++) {
        activity[b] /= samples[b];
        wheels[b] /= samples[b];
        turn[b] /= samples[b];
        for (uint32_t g = 0; g < groups_count; g++) top_minus_bottom[b][g] /= samples[b];
    }

    result->activity_lit = (activity[PR_BLOCK_LEFT] + activity[PR_BLOCK_RIGHT]) / 2.0;
    result->activity_dark = activity[PR_BLOCK_DARK];
    result->wheels_lit = (wheels[PR_BLOCK_LEFT] + wheels[PR_BLOCK_RIGHT]) / 2.0;
    // Turning left with light on the left and right with light on the right is turning towards the light.
    result->steering = turn[PR_BLOCK_LEFT] - turn[PR_BLOCK_RIGHT];
    for (uint32_t g = 0; g < groups_count; g++) {
        result->side_signal[g] = top_minus_bottom[PR_BLOCK_LEFT][g] - top_minus_bottom[PR_BLOCK_RIGHT][g];
    }

    bhm_cortex2d_t* cortex = brain.context->even_cortex;
    double syn_sum = 0.0;
    for (bhm_cortex_size_t i = 0; i < cortex->width * cortex->height; i++) {
        syn_sum += cortex->neurons[i].syn_count;
    }
    result->syn_count = syn_sum / (cortex->width * cortex->height);

    bhm_ctx2d_destroy(brain.context);

    return BHM_ERROR_NONE;
}

/// @brief Computes the mean and standard error of one of the results' values, read by [get].
static void pr_stats(
    pr_result_t* results,
    uint32_t count,
    double (*get)(pr_result_t*),
    double* mean,
    double* se
) {
    double sum = 0.0;
    for (uint32_t i = 0; i < count; i++) sum += get(&(results[i]));
    *mean = sum / count;

    double var = 0.0;
    for (uint32_t i = 0; i < count; i++) var += (get(&(results[i])) - *mean) * (get(&(results[i])) - *mean);
    *se = sqrt(var / (count - 1) / count);
}

static double pr_get_activity_lit(pr_result_t* r) { return r->activity_lit; }
static double pr_get_activity_dark(pr_result_t* r) { return r->activity_dark; }
static double pr_get_wheels_lit(pr_result_t* r) { return r->wheels_lit; }
static double pr_get_steering(pr_result_t* r) { return r->steering; }
static double pr_get_abs_steering(pr_result_t* r) { return fabs(r->steering); }
static double pr_get_syn_count(pr_result_t* r) { return r->syn_count; }

int main(int argc, char **argv) {
    // Homeostatic plasticity parameters, from the command line: probe [synscale_chance [target_pulse]].
    bhm_chance_t synscale_chance = argc > 1 ? (bhm_chance_t) strtoul(argv[1], NULL, 0) : BHM_DEFAULT_SYNSCALE_CHANCE;
    bhm_ticks_count_t target_pulse = argc > 2 ? (bhm_ticks_count_t) strtoul(argv[2], NULL, 0) : BHM_DEFAULT_TARGET_PULSE;
    bhm_cortex_size_t width = argc > 3 ? (bhm_cortex_size_t) strtol(argv[3], NULL, 0) : PT_CORTEX_WIDTH;
    bhm_nh_radius_t nh_radius = argc > 4 ? (bhm_nh_radius_t) strtol(argv[4], NULL, 0) : PT_NH_RADIUS;

    // Both patches must fit side by side, and the side signal profile must fit its array.
    if (width < 2 * (PT_PATCH_MARGIN + PT_PATCH_SIZE) || width > PR_MAX_PROFILE_GROUPS * PR_PROFILE_GROUP) {
        printf("There was an error with the width: it must be between %d and %d\n", 2 * (PT_PATCH_MARGIN + PT_PATCH_SIZE), PR_MAX_PROFILE_GROUPS * PR_PROFILE_GROUP);
        return 1;
    }
    uint32_t groups_count = (width + PR_PROFILE_GROUP - 1) / PR_PROFILE_GROUP;
    pr_result_t results[PR_RATIOS_COUNT][PR_SEEDS_COUNT];
    bhm_error_code_t errors[PR_RATIOS_COUNT][PR_SEEDS_COUNT];

    // Brains are independent, so they're probed in parallel.
    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (uint32_t r = 0; r < PR_RATIOS_COUNT; r++) {
        for (uint32_t s = 0; s < PR_SEEDS_COUNT; s++) {
            errors[r][s] = pr_probe_brain(pr_inhexc_ratios[r], synscale_chance, target_pulse, width, nh_radius, s + 1, &(results[r][s]));
        }
    }

    for (uint32_t r = 0; r < PR_RATIOS_COUNT; r++) {
        for (uint32_t s = 0; s < PR_SEEDS_COUNT; s++) {
            if (errors[r][s] != BHM_ERROR_NONE) {
                printf("There was an error probing a brain: %d\n", errors[r][s]);
                return 1;
            }
        }
    }

    printf("synscale_chance: 0x%04X, target_pulse: %u, width: %d, nh_radius: %d\n", synscale_chance, target_pulse, width, nh_radius);
    printf("Newborn brains, %d seeds each, mean +- standard error. Firing rates and speeds are between 0 and 1.\n", PR_SEEDS_COUNT);
    printf("steering > 0 turns towards the light, < 0 away from it.\n\n");
    printf(" inh%% | activity lit  | activity dark | wheels lit    | steering       | |steering|    | synapses\n");
    printf("------+---------------+---------------+---------------+----------------+---------------+---------\n");

    double (*getters[])(pr_result_t*) = {
        pr_get_activity_lit,
        pr_get_activity_dark,
        pr_get_wheels_lit,
        pr_get_steering,
        pr_get_abs_steering,
        pr_get_syn_count
    };

    for (uint32_t r = 0; r < PR_RATIOS_COUNT; r++) {
        double mean[6];
        double se[6];
        for (uint32_t g = 0; g < 6; g++) {
            pr_stats(results[r], PR_SEEDS_COUNT, getters[g], &(mean[g]), &(se[g]));
        }

        printf(" %4u | %.3f +- %.3f | %.3f +- %.3f | %.3f +- %.3f | %+.3f +- %.3f | %.3f +- %.3f | %5.1f\n",
            pr_inhexc_ratios[r],
            mean[0], se[0],
            mean[1], se[1],
            mean[2], se[2],
            mean[3], se[3],
            mean[4], se[4],
            mean[5]);
    }

    printf("\nSide signal by columns, from the sensors (left) to the wheels (right), mean over seeds:\n\n");
    printf(" inh%% |");
    for (uint32_t g = 0; g < groups_count; g++) printf("  x %2u-%-2u |", g * PR_PROFILE_GROUP, (g + 1) * PR_PROFILE_GROUP < width ? (g + 1) * PR_PROFILE_GROUP - 1 : width - 1);
    printf("\n------+");
    for (uint32_t g = 0; g < groups_count; g++) printf("----------+");
    printf("\n");
    for (uint32_t r = 0; r < PR_RATIOS_COUNT; r++) {
        printf(" %4u |", pr_inhexc_ratios[r]);
        for (uint32_t g = 0; g < groups_count; g++) {
            double sum = 0.0;
            for (uint32_t s = 0; s < PR_SEEDS_COUNT; s++) sum += results[r][s].side_signal[g];
            printf("  %+.3f  |", sum / PR_SEEDS_COUNT);
        }
        printf("\n");
    }

    return 0;
}
