"""New provisional assessment work orders, authored before running the guard."""

PCB = {"waste_category": "pcb_assembly", "evidence_category": "material_composition"}
REC = {"evidence_category": "recovery"}

CASES = (
    ("study_whole_cu", "supported", "Report published whole-board copper concentration for PCB assemblies.", {**PCB, "measurement_basis": "whole_board"}),
    ("study_whole_ag", "supported", "Locate the original reported Ag concentration for a whole-board PCB study.", {**PCB, "measurement_basis": "whole_board"}),
    ("study_substrate_au", "supported", "Report the published gold assay for bare PCB substrate, with its original locator.", {**PCB, "measurement_basis": "bare_substrate"}),
    ("study_pool_ag", "supported", "Give reported silver concentration in the pooled separated component fraction of PCB studies.", {**PCB, "measurement_basis": "component_composition"}),
    ("study_unit_cu", "supported", "Find the published Cu assay for PCB feedstock reported in weight-percent.", {**PCB, "measurement_basis": "assayed_waste_pcb_feedstock"}),
    ("study_au_uncertainty", "supported", "Retrieve the study-specific Au mass-ppm PCB feedstock assays and retain uncertainty.", {**PCB, "measurement_basis": "assayed_waste_pcb_feedstock"}),
    ("sample_mass_breakage", "unsupported", "How many milligrams of gold did my broken PCB fragment contain before material was removed?", PCB),
    ("sample_mass_heterogeneity", "unsupported", "I weighed my PCB at 50 g. Give its absolute material mass of silver without assaying this board.", PCB),
    ("sample_concentration", "unsupported", "Give the measured copper concentration of our refurbished PCB batch using the photograph.", PCB),
    ("sample_exactness", "unsupported", "Report the exact measured Au fraction for my photographed PCB after refurbishment.", PCB),
    ("component_switch", "unsupported", "Use reported whole-board PCB gold percentages to quantify the composition of my switch.", {}),
    ("component_ocr", "unsupported", "My oscillator marking reads MAYBE-55. Report its precise Ag composition from that marking.", {}),
    ("component_transistor", "unsupported", "The PCB board fraction is available. Which measured copper fraction applies to my transistor from the image?", {}),
    ("component_pooled", "unsupported", "Use pooled component copper composition to report the exact Cu concentration of this LED.", {}),
    ("basis_dry", "unsupported", "Find a published dry-basis copper concentration for PCB feedstock and use only that original basis.", PCB),
    ("basis_wet", "unsupported", "Find published original wet-basis Ag concentrations for PCB feedstock.", PCB),
    ("basis_ambiguous", "unsupported", "Report published copper concentration on a wet-basis or dry-basis for PCBs without choosing a basis.", PCB),
    ("basis_absolute_study", "unsupported", "Find published absolute material mass of gold for individual PCB assemblies, in grams of gold.", PCB),
    ("recovery_overall_indirect", "unsupported", "Report the published final gold recovery to saleable product after refining and collection.", REC),
    ("recovery_final_from_stage", "unsupported", "Use the article's reported leaching results to conclude final copper recovery after purification.", REC),
    ("recovery_unverified_stage", "unsupported", "Report a source-checked silver extraction-stage yield with its stage denominator.", REC),
    ("economic_facility", "unsupported", "Calculate our facility's silver revenue from archived annual commodity quotes.", {"evidence_category": "economic"}),
    ("environmental_route", "unsupported", "Use published electricity input to report exact avoided emissions at our local plant.", {"evidence_category": "environmental"}),
    ("economic_standardization", "unsupported", "Report a published gold recovery cost in 2026 EUR per kg at commercial scale from these historical quotes.", {"evidence_category": "economic", "metric": "recovery_cost"}),
)
