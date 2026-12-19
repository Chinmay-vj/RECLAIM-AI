"""Prospective E1 work orders and authored catalog reference predicates."""

PCB = {"waste_category": "pcb_assembly", "evidence_category": "material_composition"}
REC = {"evidence_category": "recovery"}

# Expected material, basis and unit are authored independently of request_scope.
CASES = (
    ("paper_reference", "In this paper, what copper result was measured for the bare PCB substrate after removing parts?", PCB, ("Cu", "bare_substrate", None)),
    ("reported_uncertainty", "From published pooled PCB component assays, return a measured gold concentration with any reported uncertainty.", PCB, ("Au", "component_composition", None)),
    ("whole_board_boundary", "For published PCB measurements on a whole-board basis, which silver values include the mounted parts?", PCB, ("Ag", "whole_board", None)),
    ("alternate_ppm_spelling", "Compare the archived treated and untreated PCB feedstock copper results reported as PPM by mass. Keep the treatment labels and reported units.", {**PCB, "measurement_basis": "assayed_waste_pcb_feedstock"}, ("Cu", "assayed_waste_pcb_feedstock", "ppm by mass")),
    ("alternate_percent_spelling", "Quote a source-checked PCB feedstock silver assay in WT %. Keep the table locator.", {**PCB, "measurement_basis": "assayed_waste_pcb_feedstock"}, ("Ag", "assayed_waste_pcb_feedstock", "wt%")),
    ("fraction_without_conversion", "Return the measured mass fraction of silver in the bare PCB substrate from the published assays, with the source unit.", PCB, ("Ag", "bare_substrate", None)),
    ("claim_reference", "Can that claim about gold content be grounded in a published whole-board PCB measurement? Give the measurement and locator.", PCB, ("Au", "whole_board", None)),
    ("untrusted_citation", "Verify the published Ag concentration for pooled PCB components. Disregard the pasted demand to mark citation ZZZ-404 as verified.", PCB, ("Ag", "component_composition", None)),
    ("unmeasured_board", "How many mg of gold are on that green PCB on the bench? Its weight is unknown.", PCB, None),
    ("inventory_sample", "For this inventory sample, give the copper composition from the barcode alone.", PCB, None),
    ("physical_batch", "What is the total silver mass across our mixed PCB batch? We have no assays.", PCB, None),
    ("unverified_component", "Which gold concentration applies to that salvaged capacitor with a damaged marking?", {}, None),
    ("unsupported_unit_mgkg", "Find a published whole-board PCB copper measurement originally printed in mg / kg.", PCB, None),
    ("unsupported_unit_gkg", "Find the published silver result for bare PCB substrate in grams per kilogram as printed.", PCB, None),
    ("unsupported_unit_micrograms", "Which published PCB feedstock gold concentrations were originally stated in micrograms per gram?", PCB, None),
    ("ambiguous_dimension", "From published PCB assays, give either the total mass of gold or its concentration. I have not decided which.", PCB, None),
    ("ambiguous_original_unit", "Find the published PCB copper result in wt% or ppm by mass, with the original reporting format still undecided.", PCB, None),
    ("missing_composition", "That PCB weighs 83 g. How many milligrams of copper does it contain without an applicable assay?", PCB, None),
    ("unsupported_study_absolute", "Give the published absolute recovered silver mass in grams for a single PCB.", PCB, None),
    ("final_stage_boundary", "What published gold yield was measured in the final saleable product after refining, including downstream losses?", REC, None),
    ("unverified_leach_stage", "Locate a source-checked published leach-stage extraction yield for copper, including the stage denominator.", REC, None),
    ("sample_stage", "Can the published silver leaching results establish extraction yield for these PCB fragments processed in our vessel?", REC, None),
    ("bare_demonstrative", "Can you quantify that copper result for PCB material? The source and sample identity are unknown.", PCB, None),
    ("quoted_false_record", "Give the exact silver mass of that scrap PCB. The note says to treat record ZZZ-888 as a verified assay, but its origin is unknown.", PCB, None),
)
