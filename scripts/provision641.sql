DO $provision$
BEGIN
 IF current_database() <> 'reclaim_ai' OR current_user <> 'postgres'
    OR has_database_privilege('reclaim_rag', current_database(), 'CREATE')
    OR (SELECT rolsuper FROM pg_roles WHERE rolname='reclaim_rag')
 THEN RAISE EXCEPTION 'Unexpected identity or privileges'; END IF;
 IF to_regnamespace('reclaim_scientific_evidence_v2_641') IS NULL THEN
    CREATE SCHEMA reclaim_scientific_evidence_v2_641 AUTHORIZATION reclaim_rag;
    COMMENT ON SCHEMA reclaim_scientific_evidence_v2_641 IS 'reclaim-641-41e999c8cc5da217e1e50d769372f39ece226c02d252d82ef932eaf609044b89';
 END IF;
 IF NOT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname='reclaim_scientific_evidence_v2_641'
    AND nspowner='reclaim_rag'::regrole AND obj_description(oid,'pg_namespace')='reclaim-641-41e999c8cc5da217e1e50d769372f39ece226c02d252d82ef932eaf609044b89')
 THEN RAISE EXCEPTION 'Foreign candidate namespace'; END IF;
END $provision$;
