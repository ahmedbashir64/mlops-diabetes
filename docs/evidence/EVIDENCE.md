# Evidence register: MLOps project (Diabetic Patient Recommendation System)

Each screenshot is mapped to a rubric area and the story it tells in the report.
✅ = captured · ⏳ = still needed

## Legacy project (context for "problem definition")
| File | Shows |
|---|---|
| ✅ 00a_legacy_gcp_dashboard_trial_ended.png | Original GCP project "Drug Recommendation System"; free trial ended, which is why it returned 503 |
| ✅ 00b_legacy_gcp_resources_cloud_run.png | Original deployment used Cloud Run |
| ✅ 00c/d/e_legacy_postman_*.png | Original endpoints: /health, /api/v1/clusters, /api/v1/analyze?cluster_id=0 |
| ✅ 01_legacy_api_revived_in_docker.png | Rebuilt API running locally in Docker, same endpoints |

## Docker / API / monitoring stack
| File | Shows |
|---|---|
| ✅ 02a_compose_stack_4_services_running.png | API + MLflow + Prometheus + Grafana via Docker Compose |
| ✅ 02b_api_health_dvc_trained_model_version.png | Container serves the model version produced by the DVC pipeline |
| ✅ 05c_grafana_dashboard_idle.png | Grafana dashboard provisioned: API up, model version, latency |
| ⏳ Grafana with prediction burst (risk/cluster/data-quality panels populated) | |
| ✅ 05a_prometheus_target_api_up.png | Prometheus scraping the API's /metrics (UP, 6 ms) |
| ✅ 05b_prometheus_5_alert_rules_loaded.png | 5 alert rules loaded: HighErrorRate, HighLatencyP95, DataQualityFailures, HighRiskShareDrift, ApiDown |

## Git / DVC / DagsHub / reproducibility
| File | Shows |
|---|---|
| ✅ 03a_dvc_repro_on_dev_machine_push_in_sync.png | Pipeline reproduced on a second machine, data pushed to DagsHub |
| ✅ 03b_dagshub_repo_connected_to_github.png | DagsHub mirrors GitHub, with DVC + git integration |
| ✅ 03c_dvc_status_cache_remote_in_sync.png | Local cache and DagsHub remote in sync |
| ✅ 03d_dagshub_profile_repo_dvc_git_mlflow.png | DagsHub repo tagged dvc · git · mlflow · github |
| ✅ 03e_dagshub_mlflow_experiments_6_runs_ci_and_local.png | 6 MLflow runs on DagsHub (CI runs train-ci-4/5 + local runs), each linked to a commit, with accuracy/F1/cluster-share metrics. The 0.47 run is the gate-blocked CI run |
| ✅ 04j / 04k | Branch → PR → checks → merge workflow |
| ⏳ Checkout of an older commit + `dvc checkout` | Recovering an earlier code + data version |

## CI/CD and quality gates (the real incidents, in order)
| File | Shows |
|---|---|
| ✅ 04a_ci_initial_runs_failed.png | First CI runs on main |
| ✅ 04b_ci_pip_audit_blocks_flask_pyarrow_cves.png | **Security gate**: pip-audit blocked the build on CVEs in flask 3.0.3 and pyarrow 18.1.0 → fixed in PR #1 |
| ✅ 04c_pr1_checks_lint_passes_after_cve_fix.png | After the fix, lint and security pass on the PR |
| ✅ 04d_ci_dvc_pull_auth_mismatch_missing_cache.png | DVC pull failed: DAGSHUB_USER was set to the GitHub name, so DVC reported the files as missing |
| ✅ 04e_ci_quality_gate_blocks_spark_agreement.png | **Quality gate**: CI-trained clustering agreed with Spark on only 99.05% (CPU/LAPACK rank-threshold issue), so deployment was blocked; root-caused and fixed with a regression test |
| ✅ 04f_ci_trivy_action_tag_missing.png | Trivy action tag removed upstream → switched to the pinned Trivy container |
| ✅ 04g_pr1_pipeline_passes_build_fails_trivy_tag.png | Same commit passed the gate on a different runner CPU, which confirms the hardware-dependence diagnosis |
| ✅ 04h_pr1_two_commits_ci_running_lint_green.png | Fix commits pushed to PR #1, CI re-running |
| ✅ 04i_pr1_all_checks_passed.png | PR #1: lint/security, pipeline + gates + tests, and image build/smoke-test/Trivy all green; AWS deploy skipped |
| ✅ 04j_pr1_merged_4_checks_passed.png | PR #1 merged into main after 4 checks passed |
| ✅ 04k_main_after_merge_16_commits.png | main after merge: 16 commits, main CI run in progress |

## AWS
| File | Shows |
|---|---|
| ✅ 06a_aws_iam_user_mlops_admin_created.png | Dedicated IAM user for CLI (root credentials never used on the command line) |
| ✅ 06b_aws_cli_caller_identity_mlops_admin.png | CLI authenticated as mlops-admin (blur the account ID in the report) |
| ✅ 06c_aws_setup_ecs_service_linked_role_error.png | New-account ECS service-linked-role race, fixed and automated in the script |
| ✅ 06d_aws_setup_complete_github_values.png | Infra provisioned: budget, ECR, S3, CloudWatch, OIDC deploy role, ECS cluster/service, SG 8080 only |

## AWS deploy + rollback (06e–07m)
CI #8 first deploy (approval gate, ECR SHA-tagged image, ECS Active, CloudWatch, $10 budget) → v2 `63f75e3` via PR #3 → rollback to v1 `f6fe3b4` with deploy.yml, proven by /model-info.
OIDC incident: CloudTrail showed GitHub's ID-based sub `repo:owner@id/repo@id:...`; trust policy fixed.

## Kubernetes on kind (08a–08h)
Cluster up, 3 replicas Running, Service NodePort 30080 /health; pod deleted → replaced (self-healing); scaled 3→5→3; liveness/readiness probes on /health; 3 endpoints behind one Service (load balancing); rolling update + rollout undo (revisions 1→2→3).

## Still to come (later phases)
AWS (budget alert, ECR image, ECS service, CloudWatch logs, deployed endpoint curl, rollback) ·
Kubernetes (3 replicas, pod self-healing, scale, rollout undo) · Airflow DAG graph + run ·
Kubeflow pipeline graph + run · MLflow registry champion/challenger · Feast materialize + online query ·
BentoML serving · Evidently drift report · Grafana alert firing · retraining DAG run
