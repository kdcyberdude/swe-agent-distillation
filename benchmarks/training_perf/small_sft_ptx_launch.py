"""Read the single PTX block declaration, including legal omitted dimensions."""
import re


def block_shape(ptx):
    matches = list(re.finditer(r'^\s*\.(reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\s*$',ptx,re.MULTILINE))
    if len(matches)!=1:
        raise ValueError('One unambiguous PTX block declaration required')
    directive,x,y,z = matches[0].groups()
    return directive,(int(x),int(y or 1),int(z or 1))
