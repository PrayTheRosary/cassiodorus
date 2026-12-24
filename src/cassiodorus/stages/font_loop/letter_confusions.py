"""Letters the recognizers read for others: (as read, as printed), by script, the commonest first.

Written by `cassiodorus confusions` from 249 train books (train1); don't edit it by hand. Kept as code so that the
stage's cache key covers it. A letter lost in reading stands with the letter before it: c for c'.
"""

from __future__ import annotations

CONFUSIONS_BY_SCRIPT = {
    "Latf": ("I>J f>ſ ſ>f n>u e>o u>n o>a V>D ß>tz c>e B>V r>x n>m ſ>j e>s r>n f>k <>ch i>l l>t ff>ſſ t>tz B>H "),
    "Latn": (
        "e>c i>í c>e i>î I>l n>u o>ó l>t d>đ u>n ả>ấ é>e b>h i>ì 1>i e>o m>n e>é å>â ẩ>ẳ h>b 1>l í>i á>a t>l ì>i i>l "
        "a>o é>ê à>â ỏ>ổ J>l i>t ề>ể l>l' a>á ấ>ầ á>ắ t>f i>ị ả>ầ a>e a>u è>ê é>è E>É 1>I à>á á>ă e>a o>e đ>d à>ả ề>ế "
        "u>a i>ï è>e â>å ầ>â n>m l>I à>a A>À i>ỉ r>n l>ł ä>ă ả>ủ ổ>ỏ a>ạ t>i f>t ẻ>ể ớ>ở I>II g>q ó>ô ắ>ầ ả>à l>i t>'t "
        "F>l' À>A å>á 0>o ó>o ï>i I>Î ả>ẳ â>ấ u>ụ á>ả ắ>ả ả>ằ 8>S a>à l>f ả>ắ ề>ê ể>ẻ hẩ>h n>h l>ll T>I v>y ô>ố ồ>ố o>ơ "
        "u>ư h>hả ế>ề ä>a k>h c>ç a>s ċ>c z>x a>ă á>â ả>â ấ>â ẩ>ả ồ>ô ẩ>ầ e>s li>h 'a>a |>I ł>l ù>u è>é l>ỉ f>ff n'>n "
        "l>d l>h s>n u>o ä>å y>v V>l' ê>e 4>A 'T>T I>H 'c>c t>c á>ầ â>ầ ê>ế ĩ>ỉ ồ>ổ ẩ>ằ ò>o ä>ã i>e c>o R>B Il>H ẹ>e "
        "i>j ầ>ắ '>l 0>O s>z d>d' á>à f>l ò>ô 'W>W u>ú a>n ll>tt n>a ă>ã ầ>ấ đd>đ i>iế ớ>ờ ữà>ữ ú>ủ ấ>ã ì>ỉ e>ê i>i' "
        "d>b J>I :>e S>g ni>m e>en r>v s>e mi>m 's>s e>è v>n ë>e é>ó ñ>n å>à i>f r>i r>r' Z>T a>â ì>î ž>ż a>ą ố>ô ỉ>ì "
        "h>ủ D>Đ ê>ề :>c ố>ỗ d>á s>s' !>l s>a 11>II e>er ll>l n>n' t>r Í>l ú>u ū>u d>o T>l a'>a å>a j>i ?>i A>h s>i "
        "in>m e>e' o>u hi>h w>u 'd>d z>i ê>è e'>e G>C à>ă ö>o ā>ä ôồ>ô è>ế ể>ế êề>ê dđ>đ ả>ẩ ó>ỏ đ>đâ ã>ấ ê>ệ ư>u ờ>ở "
        "i>r g>t n>in H>II s>ś e>ę u>ut ä>â s>st v>u ss>s s'>s l'>l u>qu c>n fi>ñ (>t o>ô c>t a>d o>ō ri>n F>E n>ng "
        "m>in ė>e h>l ô>ó ọ>o 4>á o>a 'e>e ü>u H>Il I>Il æ>œ t>tt ec>e ā>a ľ>ł ý>y ã>ầ ô>ò u>uố ò>ờ h>hầ ô>ồ ó>ớ ú>ũ "
        "ù>ủ ấ>ằ ở>ỷ ờở>ờ "
    ),
}


def list_confusions(script: str) -> list[tuple[str, str]]:
    """The confusions met in print of this script (ISO 15924); those of roman type for a script not listed."""
    return [tuple(pair.split(">")) for pair in CONFUSIONS_BY_SCRIPT.get(script, CONFUSIONS_BY_SCRIPT["Latn"]).split()]
