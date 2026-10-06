"""Original reviewed PP1 capture; fixed prospective TEST command guard."""
import paired_internal_validation_capture_v2 as original
import paired_internal_TEST84_common_v1 as v

source, c = original.source, original.c
install_capture = original.install_capture
main = v.clone(original.main, v=v, install_capture=install_capture)

if __name__ == '__main__': main()
