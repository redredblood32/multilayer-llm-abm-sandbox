"""The streaming audit export preserves text and partition join identities."""
from openpyxl import load_workbook

from reflection_engine.Reflection_engine_main.dataset_measurement import _write_dataset_workbook
from reflection_engine.Reflection_engine_main.result_export_workbook import scalar


class _Rows:
    def __init__(self, rows):
        self.rows=rows

    def count_rows(self, name):
        return len(self.rows)

    def iter_rows(self, name):
        yield from self.rows


def test_streaming_export_partitions_rows_columns_and_spools_lossless_text(tmp_path):
    rows=[{**{f"col_{column}":f"={row}::{column}::"+"x"*225 for column in range(9)},
           "integer":12345678901234567,"control":"a\x01b"} for row in range(7)]
    target=tmp_path/"audit.xlsx"
    assert _write_dataset_workbook(_Rows(rows),target,["audit"],max_rows=4,max_columns=6,max_text=100)=={"audit":7}
    workbook=load_workbook(target,read_only=True,data_only=False)
    try:
        continuations={}
        for sheet in workbook:
            if not sheet.title.startswith("Long text"):
                continue
            values=sheet.iter_rows(values_only=True);headers=next(values)
            for values_row in values:
                value=dict(zip(headers,values_row))
                identity=(value["sheet"],value["row_number"],value["column"])
                continuations.setdefault(identity,[]).append((value["part_number"],value["text"]))
        recovered={}
        for sheet in workbook:
            if sheet.title.startswith("Long text") or sheet.title=="Guide":
                continue
            values=sheet.iter_rows();headers=[cell.value for cell in next(values)]
            for excel_row,cells in enumerate(values,2):
                content=dict(zip(headers,cells));source_row=content.pop("source_row").value
                for key,cell in content.items():
                    value=cell.value
                    if isinstance(value,str):
                        assert cell.data_type=="s"
                        chunks=continuations.get((sheet.title,excel_row,key),[])
                        value+="".join(chunk for _,chunk in sorted(chunks))
                    recovered.setdefault(source_row-1,{})[key]=value
        assert recovered=={index:{key:scalar(value) for key,value in row.items()} for index,row in enumerate(rows)}
        assert workbook.sheetnames[-1]=="Guide"
    finally:
        workbook.close()


def test_streaming_export_uses_real_excel_text_limit_without_truncation(tmp_path):
    text="=SUM(A1:A2)"+"é"*40000
    target=tmp_path/"long.xlsx"
    _write_dataset_workbook(_Rows([{"answer":text}]),target,["answers"],
                            max_rows=1_048_576,max_columns=16_384,max_text=32767)
    book=load_workbook(target,read_only=True,data_only=False)
    try:
        original=book["answers_r1"]["A2"]
        continuation=book["Long text_r1"]["E2"]
        assert len(original.value)==32767
        assert original.value+continuation.value==text
        assert original.data_type==continuation.data_type=="s"
    finally:
        book.close()
