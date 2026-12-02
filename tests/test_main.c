#include "tests.h"

typedef struct {
    const char* name;
    int (*function)();
} bhm_test_t;

int main(int argc, char **argv) {
    bhm_test_t tests[] = {
        {"BHM_ROTR_MASK rotates masks", test_rotr_mask},
        {"syn_count matches synac_mask", test_syn_count_matches_synac_mask},
        {"tot_syn_strength matches strength masks", test_tot_syn_strength_matches_masks},
        {"syn_count within max_syn_count", test_syn_count_within_max},
        {"tot_syn_strength within max_tot_strength", test_tot_syn_strength_within_max},
        {"modulation keeps bookkeeping consistent", test_modulation_keeps_bookkeeping},
        {"modulation rewards eligible synapse", test_modulation_rewards_eligible_synapse},
        {"modulation punishes eligible synapse", test_modulation_punishes_eligible_synapse},
        {"modulation ignores non-eligible synapses", test_modulation_ignores_non_eligible_synapses},
        {"modulation is summed, clamped and reset", test_modulation_add_clamps},
        {"homeostasis keeps bookkeeping consistent", test_homeostasis_keeps_bookkeeping},
        {"homeostasis calms active neuron", test_homeostasis_calms_active_neuron},
        {"homeostasis excites quiet neuron", test_homeostasis_excites_quiet_neuron},
        {"homeostasis ignores neuron on target", test_homeostasis_ignores_neuron_on_target},
        {"homeostasis setters check ranges", test_homeostasis_setters_check_ranges},
        {"bhm_mutate_value steps and clamps", test_mutate_value},
        {"mutation happens and stays in range", test_mutation_happens_and_stays_in_range},
        {"breed inherits from the right parents' fields", test_breed_inherits_from_parents},
        {"set max syn count reaches neurons", test_set_max_syn_count_reaches_neurons},
        {"neurons differ between cortices", test_neurons_differ_between_cortices},
    };
    uint32_t tests_count = sizeof(tests) / sizeof(bhm_test_t);
    uint32_t failed_count = 0;

    for (uint32_t i = 0; i < tests_count; i++) {
        printf("[%d/%d] %s\n", i + 1, tests_count, tests[i].name);

        if (tests[i].function() != 0) {
            printf("    FAILED\n");
            failed_count++;
        } else {
            printf("    OK\n");
        }
    }

    printf("\n%d passed, %d failed\n", tests_count - failed_count, failed_count);

    // A non-zero exit code makes make (and CI) aware of the failure.
    return failed_count > 0 ? 1 : 0;
}
