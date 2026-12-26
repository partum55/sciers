"""``scipy.io.arff``: tables in the ARFF format of Weka."""

import datetime
import math
import re

import numers as _nm

from ._objects import ObjectArray

__all__ = ["ArffError", "MetaData", "ParseArffError", "loadarff"]

# The letters of dates in Java, those of ``strptime``, and the unit that a date has if it has nothing smaller.
_DATES = ("yyyy", "%Y", "Y"), ("yy", "%y", "Y"), ("MM", "%m", "M"), ("dd", "%d", "D"), ("HH", "%H", "h"), (
    "mm", "%M", "m"), ("ss", "%S", "s")


class ArffError(OSError):
    """An ARFF file cannot be read."""


class ParseArffError(ArffError):
    """The header of an ARFF file is wrong."""


class _Attribute:
    """A column. ``range`` has the values of a nominal one, or the format of a date."""

    def __init__(self, name, text):
        self.name, self.range, lower = name, None, text.lower()
        if text.startswith("{"):
            if "}" not in text:
                raise ValueError("This does not look like a nominal string")
            self.type_name = "nominal"
            self.range = self.values = tuple(_split(text[1:text.rindex("}")]))
            self.dtype = f"S{max(1, *(len(value.encode()) for value in self.values))}"
        elif lower.startswith(("numeric", "int", "real")):
            self.type_name, self.dtype = "numeric", "f8"
        elif lower.startswith("date"):
            self.type_name = "date"
            self.range, unit = _date_format(text)
            self.date_format, self.dtype = self.range, f"M8[{unit}]"
        elif lower.startswith("string"):
            self.type_name = "string"
        elif lower.startswith("relational"):
            self.type_name, self.dtype, self.attributes = "relational", None, []
        else:
            raise ParseArffError(f"unknown attribute {text}")

    def column(self, texts):
        """The elements of the column from their texts."""
        if self.type_name == "numeric":
            return _nm.array([math.nan if "?" in text else float(text) for text in texts], "f8")
        if self.type_name == "nominal":
            for text in texts:
                if text != "?" and text not in self.values:
                    raise ValueError(f"{text} value not in {self.values}")
            return _nm.array([text.encode() for text in texts], self.dtype)
        if self.type_name == "date":
            texts = (text.strip().strip("'").strip('"') for text in texts)
            return _nm.array(["NaT" if text == "?" else
                              datetime.datetime.strptime(text, self.date_format).isoformat() for text in texts],
                             "M8[us]").astype(self.dtype)
        # A relational attribute has a table in each element, whose lines are written with ``\n`` between them.
        rows = (text.encode("latin1", "backslashreplace").decode("unicode-escape").split("\n") for text in texts)
        return [_table(self.attributes, lines) for lines in rows]


def _date_format(text):
    found = re.match(r"date\s+[\"']?(.+?)[\"']?$", text, re.IGNORECASE)
    if not found:
        raise ValueError("Invalid or no date format")
    pattern, unit = found[1].strip(), None
    for java, python, name in _DATES:
        if java in pattern:
            pattern, unit = pattern.replace(java, python), name
    if "z" in pattern.lower():
        raise ValueError("Date type attributes with time zone not supported, yet")
    if unit is None:
        raise ValueError("Invalid or unsupported date format")
    try:
        datetime.datetime.strptime("", pattern)
    except re.error:  # as of a pattern that has the year twice
        raise ValueError(f"Invalid date format {found[1]}") from None
    except ValueError:  # no text is no date
        pass
    return pattern, unit


_FIELDS = {delimiter: re.compile(rf"""\s*+(?:'((?:[^'\\]|\\.)*+)'\s*+(?={delimiter}|$)|"""
                                 rf""""((?:[^"\\]|\\.)*+)"\s*+(?={delimiter}|$)|([^{delimiter}]*+))(?:{delimiter}|$)""")
           for delimiter in (",", "\t")}


def _split(line, delimiter=None):
    """The fields of a line, without the spaces around them and the quotes of those that have them."""
    line = line.strip()
    if delimiter is None:
        delimiter = _delimiter(line)
    if "'" not in line and '"' not in line:
        return [field.strip() for field in line.split(delimiter)]
    fields, at, read = [], 0, _FIELDS[delimiter].match
    while True:
        found = read(line, at)
        single, double, plain = found.groups()
        fields.append(plain.strip() if plain is not None else double if single is None else single)
        at = found.end()
        if at == len(line):
            # A delimiter at the end has an empty field after it.
            return fields + [""] if found[0].endswith(delimiter) else fields


def _delimiter(line):
    return "\t" if "\t" in line and "," not in re.sub(r"'[^']*'|\"[^\"]*\"", "", line) else ","


def _table(attributes, lines):
    """The array of the lines with data."""
    rows, delimiter = [], None
    for line in lines:
        if line.startswith("%") or not line.strip():
            continue
        if delimiter is None:
            delimiter = _delimiter(line.strip())
        row = _split(line, delimiter)
        if len(row) < len(attributes):
            raise ValueError(f"A line has {len(row)} values for {len(attributes)} attributes: {line.strip()[:100]}")
        rows.append(row[:len(attributes)])
    columns = zip(*rows, strict=True) if rows else [()] * len(attributes)
    columns = {a.name: a.column(texts) for a, texts in zip(attributes, columns, strict=True)}
    if any(a.dtype is None for a in attributes):
        return ObjectArray(columns, (len(rows),))
    table = _nm.empty(len(rows), [(a.name, a.dtype) for a in attributes])
    for name, column in columns.items():
        table[name] = column
    return table


def _read_attributes(lines, end):
    """The attributes up to the line that ``end`` matches, and the name of the table if there is one."""
    relation, attributes = None, []
    for line in lines:
        line = line.strip()
        if re.match(end, line, re.IGNORECASE):
            names = {a.name for a in attributes}
            if len(names) != len(attributes):
                raise ValueError("Two attributes have the same name.")
            return relation, attributes
        if not line.startswith("@"):
            continue
        if found := re.match(r"@relation\s*(\S*)", line, re.IGNORECASE):
            relation = found[1]
        elif found := re.match(r"@attribute\s*(?:'([^']+)'|(\S+))\s+(\S.*)", line, re.IGNORECASE):
            attribute = _Attribute((found[1] or found[2]).strip(), found[3])
            attributes.append(attribute)
            if attribute.type_name == "relational":
                _, attribute.attributes = _read_attributes(lines, rf"@end\s*{re.escape(attribute.name)}$")
        else:
            raise ValueError(f"Error parsing line {line}")
    raise ValueError("The file ends within the header.")


def read_header(lines):
    """The name of the table in a file, and its attributes."""
    return _read_attributes(iter(lines), "@data")


class MetaData:
    """The name of a table, ``name``, and its attributes, which can be iterated over by name.

    Indexing with the name of one gives its type, and its range: the values of a nominal attribute, the format of a date,
    and ``None`` for others.

    Examples
    --------
    >>> import io
    >>> from sciers.io import arff
    >>> file = io.StringIO('''@relation test
    ... @attribute width numeric
    ... @attribute color {red,green,blue}
    ... @data
    ... 5.0,red
    ... ?,green''')
    >>> data, meta = arff.loadarff(file)
    >>> meta.names(), meta.types()
    (['width', 'color'], ['numeric', 'nominal'])
    >>> meta["color"]
    ('nominal', ('red', 'green', 'blue'))
    >>> data["width"]
    array([ 5., nan])
    """

    def __init__(self, rel, attr):
        self.name = rel
        self._attributes = {a.name: a for a in attr}

    def __repr__(self):
        lines = [f"Dataset: {self.name}"]
        for name, (kind, values) in ((name, self[name]) for name in self):
            lines.append(f"\t{name}'s type is {kind}" + (f", range is {values}" if values else ""))
        return "\n".join(lines) + "\n"

    def __iter__(self):
        return iter(self._attributes)

    def __getitem__(self, key):
        attribute = self._attributes[key]
        return attribute.type_name, attribute.range

    def names(self):
        """The names of the attributes."""
        return list(self._attributes)

    def types(self):
        """The types of the attributes."""
        return [a.type_name for a in self._attributes.values()]


def loadarff(f):
    """The table in an ARFF file.

    Numeric, nominal, date and relational attributes can be read, not strings nor sparse data.

    Parameters
    ----------
    f : str, path or file-like
        The file; one that is open must be open as text.

    Returns
    -------
    data : Array
        A structured array with a field for each attribute: ``float64``, bytes, ``datetime64``, or a table for each
        element of a relational attribute. Missing numbers are ``nan``, and missing nominal values ``b"?"``.
    meta : MetaData
        The names and types of the attributes.

    Raises
    ------
    ParseArffError
        If the header is wrong.
    NotImplementedError
        If there are attributes of strings.
    """
    if not hasattr(f, "read"):
        with open(f) as file:
            return loadarff(file)
    lines = iter(f)
    try:
        name, attributes = read_header(lines)
    except ValueError as e:
        raise ParseArffError(f"Error while parsing header, error was: {e}") from e
    if _has_strings(attributes):
        raise NotImplementedError("String attributes not supported yet, sorry")
    return _table(attributes, lines), MetaData(name, attributes)


def _has_strings(attributes):
    return any(a.type_name == "string" or (a.type_name == "relational" and _has_strings(a.attributes))
               for a in attributes)
