//! Physical and mathematical constants, and units in terms of SI: `scipy.constants`.
//!
//! The units are factors: `3.0 * MILE` is three miles in metres, and `x / MILE` is `x` metres in
//! miles. The measured constants are CODATA's recommended values of 2022, all of which
//! [`physical_constant`] finds by name.
//!
//! ```
//! use sciers::constants::{self, MILE, MINUTE, PLANCK, SPEED_OF_LIGHT};
//!
//! assert_eq!(10.0 * MILE / MINUTE, 268.224);
//! assert_eq!(PLANCK * SPEED_OF_LIGHT, 1.9864458571489286e-25);
//! let m = constants::physical_constant("muon mass").unwrap();
//! assert_eq!((m.value, m.unit, m.uncertainty), (1.883531627e-28, "kg", 4.2e-36));
//! ```

macro_rules! constants {
    ($($name:ident $unit:literal [$($python:ident)*] = $value:expr;)*) => {
        $(
            #[doc = concat!("In ", $unit, "; in SciPy", $(" `", stringify!($python), "`",)* ".")]
            pub const $name: f64 = $value;
        )*
        /// Every constant above under each of its names in `scipy.constants`.
        pub const NAMED: &[(&str, f64)] = &[$($((stringify!($python), $name),)*)*];
    };
}

constants! {
    PI "units of 1" [pi] = std::f64::consts::PI;
    GOLDEN_RATIO "units of 1" [golden golden_ratio] = 1.618033988749895;

    QUETTA "units of 1" [quetta] = 1e30;
    RONNA "units of 1" [ronna] = 1e27;
    YOTTA "units of 1" [yotta] = 1e24;
    ZETTA "units of 1" [zetta] = 1e21;
    EXA "units of 1" [exa] = 1e18;
    PETA "units of 1" [peta] = 1e15;
    TERA "units of 1" [tera] = 1e12;
    GIGA "units of 1" [giga] = 1e9;
    MEGA "units of 1" [mega] = 1e6;
    KILO "units of 1" [kilo] = 1e3;
    HECTO "units of 1" [hecto] = 1e2;
    DEKA "units of 1" [deka] = 1e1;
    DECI "units of 1" [deci] = 1e-1;
    CENTI "units of 1" [centi] = 1e-2;
    MILLI "units of 1" [milli] = 1e-3;
    MICRO "units of 1" [micro] = 1e-6;
    NANO "units of 1" [nano] = 1e-9;
    PICO "units of 1" [pico] = 1e-12;
    FEMTO "units of 1" [femto] = 1e-15;
    ATTO "units of 1" [atto] = 1e-18;
    ZEPTO "units of 1" [zepto] = 1e-21;
    YOCTO "units of 1" [yocto] = 1e-24;
    RONTO "units of 1" [ronto] = 1e-27;
    QUECTO "units of 1" [quecto] = 1e-30;

    KIBI "units of 1" [kibi] = 1024.0;
    MEBI "units of 1" [mebi] = 1024.0 * KIBI;
    GIBI "units of 1" [gibi] = 1024.0 * MEBI;
    TEBI "units of 1" [tebi] = 1024.0 * GIBI;
    PEBI "units of 1" [pebi] = 1024.0 * TEBI;
    EXBI "units of 1" [exbi] = 1024.0 * PEBI;
    ZEBI "units of 1" [zebi] = 1024.0 * EXBI;
    YOBI "units of 1" [yobi] = 1024.0 * ZEBI;

    // Of CODATA 2022. A test compares them with the table.
    SPEED_OF_LIGHT "m/s" [c speed_of_light] = 299792458.0;
    VACUUM_PERMEABILITY "N/A²" [mu_0] = 1.25663706127e-6;
    VACUUM_PERMITTIVITY "F/m" [epsilon_0] = 8.8541878188e-12;
    PLANCK "J s" [h Planck] = 6.62607015e-34;
    REDUCED_PLANCK "J s" [hbar] = 1.0545718176461565e-34;
    GRAVITATIONAL_CONSTANT "m³/(kg s²)" [G gravitational_constant] = 6.67430e-11;
    STANDARD_GRAVITY "m/s²" [g] = 9.80665;
    ELEMENTARY_CHARGE "C" [e elementary_charge] = 1.602176634e-19;
    GAS_CONSTANT "J/(mol K)" [R gas_constant] = 8.31446261815324;
    FINE_STRUCTURE "units of 1" [alpha fine_structure] = 7.2973525643e-3;
    AVOGADRO "1/mol" [N_A Avogadro] = 6.02214076e23;
    BOLTZMANN "J/K" [k Boltzmann] = 1.380649e-23;
    STEFAN_BOLTZMANN "W/(m² K⁴)" [sigma Stefan_Boltzmann] = 5.6703744191844314e-8;
    WIEN "m K" [Wien] = 2.8977719551851727e-3;
    RYDBERG "1/m" [Rydberg] = 10973731.568157;
    ELECTRON_MASS "kg" [m_e electron_mass] = 9.1093837139e-31;
    PROTON_MASS "kg" [m_p proton_mass] = 1.67262192595e-27;
    NEUTRON_MASS "kg" [m_n neutron_mass] = 1.67492750056e-27;
    ATOMIC_MASS "kg" [m_u u atomic_mass] = 1.66053906892e-27;
    ATMOSPHERE "Pa" [atm atmosphere] = 101325.0;

    GRAM "kg" [gram] = 1e-3;
    METRIC_TON "kg" [metric_ton] = 1e3;
    GRAIN "kg" [grain] = 64.79891e-6;
    POUND "kg" [lb pound] = 7000.0 * GRAIN;
    BLOB "kg" [blob slinch] = POUND * STANDARD_GRAVITY / INCH;
    SLUG "kg" [slug] = BLOB / 12.0;
    OUNCE "kg" [oz ounce] = POUND / 16.0;
    STONE "kg" [stone] = 14.0 * POUND;
    LONG_TON "kg" [long_ton] = 2240.0 * POUND;
    SHORT_TON "kg" [short_ton] = 2000.0 * POUND;
    TROY_OUNCE "kg" [troy_ounce] = 480.0 * GRAIN;
    TROY_POUND "kg" [troy_pound] = 12.0 * TROY_OUNCE;
    CARAT "kg" [carat] = 200e-6;

    DEGREE "rad" [degree] = PI / 180.0;
    ARCMINUTE "rad" [arcmin arcminute] = DEGREE / 60.0;
    ARCSECOND "rad" [arcsec arcsecond] = ARCMINUTE / 60.0;

    MINUTE "s" [minute] = 60.0;
    HOUR "s" [hour] = 60.0 * MINUTE;
    DAY "s" [day] = 24.0 * HOUR;
    WEEK "s" [week] = 7.0 * DAY;
    YEAR "s" [year] = 365.0 * DAY;
    JULIAN_YEAR "s" [Julian_year] = 365.25 * DAY;

    INCH "m" [inch] = 0.0254;
    FOOT "m" [foot] = 12.0 * INCH;
    YARD "m" [yard] = 3.0 * FOOT;
    MILE "m" [mile] = 1760.0 * YARD;
    MIL "m" [mil] = INCH / 1000.0;
    POINT "m" [pt point] = INCH / 72.0;
    SURVEY_FOOT "m" [survey_foot] = 1200.0 / 3937.0;
    SURVEY_MILE "m" [survey_mile] = 5280.0 * SURVEY_FOOT;
    NAUTICAL_MILE "m" [nautical_mile] = 1852.0;
    FERMI "m" [fermi] = 1e-15;
    ANGSTROM "m" [angstrom] = 1e-10;
    MICRON "m" [micron] = 1e-6;
    ASTRONOMICAL_UNIT "m" [au astronomical_unit] = 149597870700.0;
    LIGHT_YEAR "m" [light_year] = JULIAN_YEAR * SPEED_OF_LIGHT;
    PARSEC "m" [parsec] = ASTRONOMICAL_UNIT / ARCSECOND;

    BAR "Pa" [bar] = 1e5;
    TORR "Pa" [torr mmHg] = ATMOSPHERE / 760.0;
    PSI "Pa" [psi] = POUND * STANDARD_GRAVITY / (INCH * INCH);

    HECTARE "m²" [hectare] = 1e4;
    ACRE "m²" [acre] = 43560.0 * (FOOT * FOOT);

    LITRE "m³" [litre liter] = 1e-3;
    GALLON "m³" [gallon gallon_US] = 231.0 * CUBIC_INCH;
    FLUID_OUNCE "m³" [fluid_ounce fluid_ounce_US] = GALLON / 128.0;
    BARREL "m³" [bbl barrel] = 42.0 * GALLON;
    IMPERIAL_GALLON "m³" [gallon_imp] = 4.54609e-3;
    IMPERIAL_FLUID_OUNCE "m³" [fluid_ounce_imp] = IMPERIAL_GALLON / 160.0;

    KILOMETRE_PER_HOUR "m/s" [kmh] = 1e3 / HOUR;
    MILE_PER_HOUR "m/s" [mph] = MILE / HOUR;
    SPEED_OF_SOUND "m/s" [mach speed_of_sound] = 340.5;
    KNOT "m/s" [knot] = NAUTICAL_MILE / HOUR;

    ZERO_CELSIUS "K" [zero_Celsius] = 273.15;
    DEGREE_FAHRENHEIT "K" [degree_Fahrenheit] = 1.0 / 1.8;

    ELECTRON_VOLT "J" [eV electron_volt] = ELEMENTARY_CHARGE;
    CALORIE "J" [calorie calorie_th] = 4.184;
    CALORIE_IT "J" [calorie_IT] = 4.1868;
    ERG "J" [erg] = 1e-7;
    BTU_TH "J" [Btu_th] = POUND * DEGREE_FAHRENHEIT * CALORIE / GRAM;
    BTU "J" [Btu Btu_IT] = POUND * DEGREE_FAHRENHEIT * CALORIE_IT / GRAM;
    TON_TNT "J" [ton_TNT] = 1e9 * CALORIE;

    HORSEPOWER "W" [hp horsepower] = 550.0 * FOOT * POUND * STANDARD_GRAVITY;

    DYNE "N" [dyn dyne] = 1e-5;
    POUND_FORCE "N" [lbf pound_force] = POUND * STANDARD_GRAVITY;
    KILOGRAM_FORCE "N" [kgf kilogram_force] = STANDARD_GRAVITY;
}

/// `INCH.powi(3)`, rounded once.
const CUBIC_INCH: f64 = 1.6387064e-5;

/// CODATA's constants, a line each with tabs between the fields: the name, value, standard
/// uncertainty (0 for exact values) and unit of the edition of 2022; then those that it no longer
/// has, with the year of the last edition that did; then older names with the names of today.
///
/// Source: NIST, <https://physics.nist.gov/cuu/Constants/>. Exact values of which NIST prints the
/// first digits are computed from the constants that define them.
const CODATA: &str = include_str!("codata.tsv");

/// One of CODATA's recommended values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalConstant {
    pub name: &'static str,
    pub value: f64,
    /// As NIST writes it, such as `J K^-1`; empty for numbers.
    pub unit: &'static str,
    /// The standard uncertainty, in the same unit; 0 for an exact value.
    pub uncertainty: f64,
    pub status: Status,
}

/// Whether the edition of 2022 has a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Current,
    /// It does, under another name.
    Renamed,
    /// It does not, and the value is that of the edition of this year.
    Withdrawn(u16),
}

fn parse(line: &'static str) -> PhysicalConstant {
    let fields: Vec<&str> = line.split('\t').collect();
    if let [name, current] = fields[..] {
        let status = Status::Renamed;
        let same = physical_constant(current).expect("a current name");
        return PhysicalConstant {
            name,
            status,
            ..same
        };
    }
    let number = |i: usize| fields[i].parse().expect("a number");
    PhysicalConstant {
        name: fields[0],
        value: number(1),
        unit: fields.get(3).copied().unwrap_or(""),
        uncertainty: number(2),
        status: fields.get(4).map_or(Status::Current, |year| {
            Status::Withdrawn(year.parse().expect("a year"))
        }),
    }
}

/// `scipy.constants.physical_constants`: all of CODATA's constants of 2022, then those of older
/// editions.
pub fn physical_constants() -> impl Iterator<Item = PhysicalConstant> {
    CODATA.lines().map(parse)
}

/// The constant that CODATA calls, or once called, `name`.
pub fn physical_constant(name: &str) -> Option<PhysicalConstant> {
    CODATA
        .lines()
        .find(|line| line.split('\t').next() == Some(name))
        .map(parse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_are_those_of_the_table() {
        for (value, name) in [
            (SPEED_OF_LIGHT, "speed of light in vacuum"),
            (VACUUM_PERMEABILITY, "vacuum mag. permeability"),
            (VACUUM_PERMITTIVITY, "vacuum electric permittivity"),
            (PLANCK, "Planck constant"),
            (REDUCED_PLANCK, "reduced Planck constant"),
            (GRAVITATIONAL_CONSTANT, "Newtonian constant of gravitation"),
            (STANDARD_GRAVITY, "standard acceleration of gravity"),
            (ELEMENTARY_CHARGE, "elementary charge"),
            (GAS_CONSTANT, "molar gas constant"),
            (FINE_STRUCTURE, "fine-structure constant"),
            (AVOGADRO, "Avogadro constant"),
            (BOLTZMANN, "Boltzmann constant"),
            (STEFAN_BOLTZMANN, "Stefan-Boltzmann constant"),
            (WIEN, "Wien wavelength displacement law constant"),
            (RYDBERG, "Rydberg constant"),
            (ELECTRON_MASS, "electron mass"),
            (PROTON_MASS, "proton mass"),
            (NEUTRON_MASS, "neutron mass"),
            (ATOMIC_MASS, "atomic mass constant"),
            (ATMOSPHERE, "standard atmosphere"),
        ] {
            assert_eq!(value, physical_constant(name).unwrap().value, "{name}");
        }
        assert_eq!(GOLDEN_RATIO, (1.0 + 5f64.sqrt()) / 2.0);
    }

    #[test]
    fn table_parses() {
        let all: Vec<_> = physical_constants().collect();
        assert_eq!(all.len(), 445);
        let current = all.iter().filter(|c| c.status == Status::Current);
        assert_eq!(current.count(), 355);
        let old = physical_constant("mag. constant").unwrap();
        assert_eq!(
            (old.status, old.value),
            (Status::Renamed, VACUUM_PERMEABILITY)
        );
        let gone = physical_constant("deuteron magn. moment").unwrap();
        assert_eq!(gone.status, Status::Withdrawn(2002));
        assert!(physical_constant("").is_none());
    }
}
