import unittest
from state_copy import accepted_state_copy


class StateCopyTests(unittest.TestCase):
    def test_temporal_block_is_native_accepted_count_minus_one(self):
        for count in range(1,6):
            segments=accepted_state_copy([10,11,12,13,14,15],0,5,count)
            self.assertEqual(segments[-1].source_block,9+count)
            self.assertEqual(segments[-1].destination_block,15)
            self.assertEqual(segments[-1].bytes,48*128*128*4)

    def test_SD_and_DS_preserve_same_accepted_tail_without_precision_conversion(self):
        for count in range(1,6):
            sd=accepted_state_copy([10,11,12,13,14,15],0,5,count,conv_layout='SD')
            ds=accepted_state_copy([10,11,12,13,14,15],0,5,count,conv_layout='DS')
            self.assertEqual(sd[0].source_byte_offset,(count-1)*10240*2)
            self.assertEqual(sd[0].bytes,sum(r.bytes for r in ds[:-1]))
            self.assertEqual(len(ds),10241)
            for i in (0,1,10239):
                self.assertEqual(ds[i].source_byte_offset,(i*7+count-1)*2)
                self.assertEqual(ds[i].destination_byte_offset,i*7*2)
                self.assertEqual(ds[i].bytes,(8-count)*2)

    def test_invalid_layout_nullblock_and_overflow_fail_before_copy(self):
        for args,kw in [(([0,1,2,3,4],0,0,1),{}), (([1,2],0,1,5),{}),
                        (([1,2,3,4,5],0,0,1),dict(conv_layout='guess')),
                        (([1,2,3,4,5],0,0,0),{})]:
            with self.assertRaises(ValueError):accepted_state_copy(*args,**kw)


if __name__=='__main__':unittest.main()
