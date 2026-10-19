import io
import unittest
from export_tiny_v3 import row_ranges


class RangeTests(unittest.TestCase):
    def test_reads_only_original_row_prefixes_and_retains_absolute_ranges(self):
        raw=bytes(range(80));record=dict(shape=[4,8],data_offsets=[0,64])
        out,ranges=row_ranges(io.BytesIO(raw),0,record,1,2,3,2)
        self.assertEqual(out,raw[16:22]+raw[32:38])
        self.assertEqual([(r['offset'],r['bytes']) for r in ranges],[(16,6),(32,6)])

    def test_out_of_bounds_shape_and_truncated_bytes_rejected(self):
        record=dict(shape=[4,8],data_offsets=[0,64])
        for row,count,columns in [(3,2,3),(0,1,9),(-1,1,1)]:
            with self.assertRaises(ValueError):row_ranges(io.BytesIO(bytes(64)),0,record,row,count,columns,2)
        with self.assertRaises(ValueError):row_ranges(io.BytesIO(bytes(10)),0,record,1,1,3,2)


if __name__=='__main__':unittest.main()
