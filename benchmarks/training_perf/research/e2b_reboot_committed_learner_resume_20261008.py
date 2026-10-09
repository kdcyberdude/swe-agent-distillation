"""Original learner CLI and arithmetic with the refreshed admission binding."""
from e2b_reboot_committed_admission_resume_20261008 import install


if __name__ == '__main__':
    install()
    from e2b_offpolicy_learner_v1 import prepared
    prepared().main()
